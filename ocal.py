#!/usr/bin/env python3
"""OCAL electronic collimator viewer for Linux (any UVC camera works).

Live view with concentric circles + crosshair at the collimator's optical axis.
Axis = image centre + (off_x, off_y) in sensor pixels; set it from the factory
constants (--offset X Y), by right-click, or by the rotation calibration (c).

Config is saved to ~/.config/ocal-collimator.json.

Requires: python3-opencv (with GUI, i.e. not the -headless build), v4l-utils.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

WIN = "OCAL"
CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "ocal-collimator.json"
DEFAULTS = dict(off_x=0.0, off_y=0.0, r0=40, step=40, n=6, crosshair=True)
SHIFT = 4                      # sub-pixel drawing precision (1/16 px)
S = 1 << SHIFT

# key codes: GTK and Qt HighGUI backends differ
K_LEFT, K_UP, K_RIGHT, K_DOWN = (65361, 2424832, 0x1000012), (65362, 2490368, 0x1000013), \
                                (65363, 2555904, 0x1000014), (65364, 2621440, 0x1000015)
K_ENTER, K_BACK, K_ESC = (10, 13, 65293, 65421), (8, 65288), (27,)

HELP = [
    "arrows  move axis 1 px (0.25 px when zoomed)   i/j/k/l  move 10 px",
    "R-click set axis here      0  reset axis to image centre",
    "+/-  inner radius   </>  spacing   [/]  number of circles   x  crosshair",
    "z  zoom 1/2/4x     e/E  exposure -/+   g/G  gain -/+   a  auto exposure",
    "c  calibration: rotate collimator in focuser, L-click the same detail",
    "   in each position, Enter = apply, Backspace = undo, Esc = cancel",
    "space  snapshot    h  hide help    q  quit",
]


def load_cfg():
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CONFIG.read_text()))
    except (OSError, ValueError):
        pass
    return cfg


def save_cfg(cfg):
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(cfg, indent=2))


class V4L2Ctl:
    """Thin wrapper over `v4l2-ctl` for exposure/gain."""

    def __init__(self, dev):
        self.dev, self.ctrls = dev, {}
        try:
            out = subprocess.run(["v4l2-ctl", "-d", dev, "-l"], capture_output=True,
                                 text=True, timeout=3).stdout
        except (OSError, subprocess.TimeoutExpired):
            print("v4l2-ctl not available - exposure/gain control disabled", file=sys.stderr)
            return
        for line in out.splitlines():
            m = re.match(r"\s*(\w+)\s+0x[0-9a-f]+\s+\((\w+)\)\s*:(.*)", line)
            if m:
                self.ctrls[m.group(1)] = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", m.group(3))}

    def find(self, *names):
        return next((n for n in names if n in self.ctrls), None)

    def get(self, name):
        return self.ctrls[name].get("value") if name else None

    def set(self, name, val):
        if not name:
            return None
        c = self.ctrls[name]
        val = int(max(c.get("min", val), min(c.get("max", val), val)))
        subprocess.run(["v4l2-ctl", "-d", self.dev, "-c", f"{name}={val}"], capture_output=True)
        c["value"] = val
        return val


def fit_centre(pts):
    """2 points -> midpoint; 3+ -> least-squares circle centre (Kasa fit)."""
    p = np.asarray(pts, float)
    if len(p) < 3:
        return p.mean(axis=0), None
    A = np.c_[p, np.ones(len(p))]
    b = -(p ** 2).sum(axis=1)
    (a, bb, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = -a / 2, -bb / 2
    r = np.sqrt(max(cx * cx + cy * cy - c, 0))
    return np.array([cx, cy]), r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-d", "--device", default="/dev/video0")
    ap.add_argument("--size", help="capture size WxH, e.g. 1280x720 (default: camera default)")
    ap.add_argument("--offset", nargs=2, type=float, metavar=("X", "Y"),
                    help="axis offset from image centre in px (factory constants); saved")
    args = ap.parse_args()

    cfg = load_cfg()
    if args.offset:
        cfg["off_x"], cfg["off_y"] = args.offset
        save_cfg(cfg)

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.device}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if args.size:
        w, h = map(int, args.size.lower().split("x"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    ctl = V4L2Ctl(args.device)
    c_exp = ctl.find("exposure_time_absolute", "exposure_absolute")
    c_gain = ctl.find("gain")
    c_auto = ctl.find("auto_exposure", "exposure_auto")

    st = dict(zoom=1, help=True, calib=False, pts=[], msg="", msg_t=0.0)
    view = dict(x0=0.0, y0=0.0, z=1.0, W=1, H=1)

    def say(m):
        st["msg"], st["msg_t"] = m, time.time()
        print(m)

    def on_mouse(ev, mx, my, flags, _):
        x, y = view["x0"] + mx / view["z"], view["y0"] + my / view["z"]
        if ev == cv2.EVENT_LBUTTONDOWN and st["calib"]:
            st["pts"].append((x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN:
            cfg["off_x"], cfg["off_y"] = x - view["W"] / 2, y - view["H"] / 2
            save_cfg(cfg)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN, on_mouse)

    fails = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            fails += 1
            if fails > 50:
                sys.exit("camera stopped delivering frames")
            time.sleep(0.02)
            continue
        fails = 0
        H, W = frame.shape[:2]
        cx, cy = W / 2 + cfg["off_x"], H / 2 + cfg["off_y"]

        # zoom around the axis
        z = st["zoom"]
        if z > 1:
            cw, ch = int(W / z), int(H / z)
            x0 = int(min(max(cx - cw / 2, 0), W - cw))
            y0 = int(min(max(cy - ch / 2, 0), H - ch))
            img = cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_LINEAR)
            zf = W / cw
        else:
            img, x0, y0, zf = frame.copy(), 0, 0, 1.0
        view.update(x0=x0, y0=y0, z=zf, W=W, H=H)

        def P(x, y):
            return int(round((x - x0) * zf * S)), int(round((y - y0) * zf * S))

        # overlay
        c = P(cx, cy)
        for i in range(cfg["n"]):
            r = cfg["r0"] + i * cfg["step"]
            cv2.circle(img, c, int(r * zf * S), (0, 255, 0) if i % 2 == 0 else (0, 200, 255),
                       1, cv2.LINE_AA, SHIFT)
        if cfg["crosshair"]:
            cv2.line(img, (c[0], 0), (c[0], H * S), (255, 255, 0), 1, cv2.LINE_AA, SHIFT)
            cv2.line(img, (0, c[1]), (W * S, c[1]), (255, 255, 0), 1, cv2.LINE_AA, SHIFT)
        cv2.circle(img, c, 2 * S, (0, 0, 255), -1, cv2.LINE_AA, SHIFT)

        if st["calib"]:
            for (px, py) in st["pts"]:
                cv2.drawMarker(img, tuple(v // S for v in P(px, py)), (255, 0, 255), cv2.MARKER_CROSS, 15, 1)
            if len(st["pts"]) >= 2:
                (fx, fy), fr = fit_centre(st["pts"])
                cv2.drawMarker(img, tuple(v // S for v in P(fx, fy)), (255, 0, 255), cv2.MARKER_DIAMOND, 15, 1)
                if fr:
                    cv2.circle(img, P(fx, fy), int(fr * zf * S), (255, 0, 255), 1, cv2.LINE_AA, SHIFT)

        # HUD
        hud = [f"{W}x{H}  axis {cx:.2f},{cy:.2f}  offset {cfg['off_x']:+.2f},{cfg['off_y']:+.2f}  "
               f"zoom {z}x  exp {ctl.get(c_exp)}  gain {ctl.get(c_gain)}"]
        if st["calib"]:
            hud.append(f"CALIBRATION: {len(st['pts'])} pts - rotate collimator, click same detail, Enter")
        if st["help"]:
            hud += HELP
        if st["msg"] and time.time() - st["msg_t"] < 3:
            hud.append(st["msg"])
        for i, t in enumerate(hud):
            y = 22 + i * 20
            cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(WIN, img)
        k = cv2.waitKeyEx(1)
        if k == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue

        mv = 0.25 if z > 1 else 1.0
        ch_ = chr(k) if 0 < k < 256 else ""
        if ch_ == "q" or (k in K_ESC and not st["calib"]):
            break
        elif k in K_ESC:
            st["calib"], st["pts"] = False, []
            say("calibration cancelled")
        elif k in K_LEFT:  cfg["off_x"] -= mv
        elif k in K_RIGHT: cfg["off_x"] += mv
        elif k in K_UP:    cfg["off_y"] -= mv
        elif k in K_DOWN:  cfg["off_y"] += mv
        elif ch_ == "j": cfg["off_x"] -= 10
        elif ch_ == "l": cfg["off_x"] += 10
        elif ch_ == "i": cfg["off_y"] -= 10
        elif ch_ == "k": cfg["off_y"] += 10
        elif ch_ == "0": cfg["off_x"] = cfg["off_y"] = 0.0
        elif ch_ in "+=": cfg["r0"] += 2
        elif ch_ == "-": cfg["r0"] = max(2, cfg["r0"] - 2)
        elif ch_ in ">.": cfg["step"] += 2
        elif ch_ in "<,": cfg["step"] = max(2, cfg["step"] - 2)
        elif ch_ == "]": cfg["n"] += 1
        elif ch_ == "[": cfg["n"] = max(1, cfg["n"] - 1)
        elif ch_ == "x": cfg["crosshair"] = not cfg["crosshair"]
        elif ch_ == "z": st["zoom"] = {1: 2, 2: 4, 4: 1}[st["zoom"]]
        elif ch_ == "h": st["help"] = not st["help"]
        elif ch_ in "eE" and c_exp:
            if c_auto:
                ctl.set(c_auto, 1)  # 1 = manual mode on UVC
            v = ctl.get(c_exp) or 1
            say(f"exposure {ctl.set(c_exp, v * 1.25 + 1 if ch_ == 'E' else v / 1.25)}")
        elif ch_ in "gG" and c_gain:
            g = ctl.ctrls[c_gain]
            d = max(1, (g.get("max", 100) - g.get("min", 0)) // 50)
            say(f"gain {ctl.set(c_gain, ctl.get(c_gain) + (d if ch_ == 'G' else -d))}")
        elif ch_ == "a" and c_auto:
            cur = ctl.get(c_auto)
            say(f"auto exposure {'on' if ctl.set(c_auto, 1 if cur != 1 else 3) == 3 else 'off'}")
        elif ch_ == "c":
            st["calib"], st["pts"] = not st["calib"], []
        elif k in K_BACK and st["pts"]:
            st["pts"].pop()
        elif k in K_ENTER and st["calib"]:
            if len(st["pts"]) < 2:
                say("need at least 2 points")
            else:
                (fx, fy), fr = fit_centre(st["pts"])
                cfg["off_x"], cfg["off_y"] = fx - W / 2, fy - H / 2
                st["calib"], st["pts"] = False, []
                say(f"axis set: offset {cfg['off_x']:+.2f},{cfg['off_y']:+.2f}"
                    + (f" (circle r={fr:.1f} px)" if fr else ""))
        elif ch_ == " ":
            fn = time.strftime("ocal_%Y%m%d_%H%M%S")
            cv2.imwrite(fn + "_raw.png", frame)
            cv2.imwrite(fn + "_overlay.png", img)
            say(f"saved {fn}_raw.png / _overlay.png")
        save_cfg(cfg)

    save_cfg(cfg)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
