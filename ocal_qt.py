#!/usr/bin/env python3
"""OCAL Electronic Collimator - Linux náhrada Windows programu OcalQt 5.0.

Funkčně odpovídá originálu: živý obraz, 3 kružnice, záměrný kříž (křížový /
tříramenný), zoom, parametry kamery, Center Code (optická osa v pixelech
plného snímku) a jemný posun středu.

Konfigurace je ve stejném formátu jako u Windows verze (config4k.txt, focus.txt),
ukládá se do ~/.config/ocal/. Soubory z Windows lze načíst tlačítkem "Import...".

Závislosti: python3-pyqt5, python3-opencv, v4l-utils.
"""
import argparse
import glob
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSettings, QSize, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen
from PyQt5.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox, QFileDialog,
                             QFormLayout, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                             QScrollArea, QSizePolicy, QSlider, QSpinBox, QToolButton, QVBoxLayout,
                             QWidget)

# Tabulka z OcalQt.exe: název zařízení -> nativní rozlišení, ke kterému se vztahuje Center Code
DEVICES = {
    "4K HD Camera": (4000, 3000), "ocal4.1": (4000, 3000), "ocal4.0": (4000, 3000),
    "USB CAMERA DSJ": (3840, 2160), "MG-X16": (3840, 2160), "ocal3.5": (3840, 2160),
    "ocal3": (3840, 2160),
    "oca calibration": (3264, 2448), "ocal2.0": (3264, 2448), "ocal2": (3264, 2448),
}
CIRCLE_DEFAULTS = [(300, 2, (80, 220, 120)), (460, 2, (255, 100, 90)), (620, 2, (90, 170, 255))]
RETICLE_DEFAULT = (420, 2, 0, (255, 220, 70))
MAX_ZOOM = 16
MEAS_COLORS = (QColor(255, 0, 255), QColor(0, 230, 255), QColor(255, 140, 0))
MEAS_NAMES = (("disc", "Disc (primary)"), ("shadow", "Shadow (secondary)"), ("mark", "Centre mark"))


# ---------------------------------------------------------------- kamera / V4L2

def list_cameras():
    """[(dev, name, native_size|None)] - jen capture uzly, podporované OCALy první."""
    cams = []
    for p in sorted(glob.glob("/sys/class/video4linux/video*"), key=lambda s: int(s.rsplit("video", 1)[1])):
        try:
            if Path(p, "index").read_text().strip() != "0":
                continue
            name = Path(p, "name").read_text().strip()
        except OSError:
            continue
        parts = {name} | {s.strip() for s in name.split(":")}
        native = next((DEVICES[k] for k in DEVICES if k in parts), None)
        cams.append(("/dev/" + os.path.basename(p), name, native))
    cams.sort(key=lambda c: c[2] is None)
    return cams


def v4l2(dev, *args):
    try:
        return subprocess.run(["v4l2-ctl", "-d", dev, *args], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def list_sizes(dev):
    """MJPG rozlišení kamery, největší první."""
    sizes, in_mjpg = set(), False
    for line in v4l2(dev, "--list-formats-ext").splitlines():
        m = re.match(r"\s*\[\d+\]: '(\w+)'", line)
        if m:
            in_mjpg = m.group(1) == "MJPG"
        m = re.search(r"Size: Discrete (\d+)x(\d+)", line)
        if m and in_mjpg:
            sizes.add((int(m.group(1)), int(m.group(2))))
    return sorted(sizes, key=lambda s: -s[0] * s[1])


def list_controls(dev):
    """{name: dict(type, min, max, step, default, value, inactive)}"""
    ctrls = {}
    for line in v4l2(dev, "-l").splitlines():
        m = re.match(r"\s*(\w+)\s+0x[0-9a-f]+\s+\((\w+)\)\s*:(.*)", line)
        if m:
            c = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", m.group(3))}
            c["type"] = m.group(2)
            ctrls[m.group(1)] = c
    return ctrls


class CaptureThread(QThread):
    opened = pyqtSignal(int, int)
    failed = pyqtSignal(str)

    def __init__(self, dev, size):
        super().__init__()
        self.dev, self.size = dev, size
        self.frame, self.seq, self.running = None, 0, True

    def run(self):
        cap = cv2.VideoCapture(self.dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            self.failed.emit(f"Unable to open the camera {self.dev}.")
            return
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        fails, first = 0, True
        while self.running:
            ok, frame = cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 60:
                    self.failed.emit("Camera stream stopped returning frames.")
                    break
                time.sleep(0.02)
                continue
            fails = 0
            if first:
                first = False
                self.opened.emit(frame.shape[1], frame.shape[0])
            self.frame = frame
            self.seq += 1
        cap.release()

    def stop(self):
        self.running = False
        self.wait(3000)


# ---------------------------------------------------------------- měření středů

def _fit_circle(pts, iters=6):
    """Robustní kružnice (Kasa + odhazování odlehlých bodů). -> (cx, cy, r, rms) | None"""
    p = np.asarray(pts, float)
    res = None
    for _ in range(iters):
        if len(p) < 20:
            break
        A = np.c_[p, np.ones(len(p))]
        (a, b, c), *_ = np.linalg.lstsq(A, -(p ** 2).sum(1), rcond=None)
        cx, cy = -a / 2, -b / 2
        rr = cx * cx + cy * cy - c
        if rr <= 0:
            break
        r = math.sqrt(rr)
        d = np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r)
        keep = d < max(1.5, 1.5 * np.median(d))
        res = (cx, cy, r, float(d[keep].std()) if keep.any() else 0.0)
        if keep.all():
            break
        p = p[keep]
    return res


def measure(frame, axis):
    """Najde ve snímku z Newtona soustředné prvky a vrátí jejich středy v px snímku:
       disc   - světlý disk (odraz primáru)          (cx, cy, r)
       shadow - tmavý kotouč v něm (stín sekundáru)   (cx, cy, r)
       mark   - malá světlá značka ve středu stínu    (cx, cy)
    Chybějící prvek = None. Počítá se na polovičním rozlišení, značka na plném."""
    out = dict(disc=None, shadow=None, mark=None)
    F = 2
    g = cv2.cvtColor(cv2.resize(frame, None, fx=1 / F, fy=1 / F, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    thr, bright = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))     # zalepit pavouka
    n, lab, st, _ = cv2.connectedComponentsWithStats(bright)
    if n < 2:
        return out
    # největší světlá oblast, která není celý snímek
    cand = [i for i in range(1, n) if 2000 < st[i, cv2.CC_STAT_AREA] < 0.6 * g.size]
    if not cand:
        return out
    i = max(cand, key=lambda i: st[i, cv2.CC_STAT_AREA])
    mask = (lab == i).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = max(cnts, key=len)
    fit = _fit_circle(outer[:, 0, :])
    if not fit or fit[3] > 3:
        return out
    dx, dy, dr, _ = fit
    out["disc"] = (dx * F + F / 2 - 0.5, dy * F + F / 2 - 0.5, dr * F)

    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [outer], -1, 1, -1)
    inner = cv2.erode(filled, np.ones((31, 31), np.uint8))
    if not inner.any():
        return out
    bm, dm = float(np.median(g[mask == 1])), float(np.percentile(g[inner == 1], 5))
    hole = ((inner == 1) & (g < (bm + dm) / 2)).astype(np.uint8)
    hole = cv2.morphologyEx(hole, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
    n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(hole)
    cand = [j for j in range(1, n2) if st2[j, cv2.CC_STAT_AREA] > 1200]
    if not cand:
        return out
    j = min(cand, key=lambda j: math.hypot(cen2[j][0] - dx, cen2[j][1] - dy))
    c2, _ = cv2.findContours((lab2 == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    fit = _fit_circle(max(c2, key=len)[:, 0, :])
    if not fit or fit[3] > 3:
        return out
    hx, hy, hr = fit[0] * F + F / 2 - 0.5, fit[1] * F + F / 2 - 0.5, fit[2] * F
    out["shadow"] = (hx, hy, hr)

    # značka: plné rozlišení, střední část stínu; střed ohraničujícího obdélníku
    R = int(hr * 0.45)
    x0, y0 = int(hx) - R, int(hy) - R
    if R > 8 and x0 >= 0 and y0 >= 0:
        roi = cv2.cvtColor(frame[y0:y0 + 2 * R, x0:x0 + 2 * R], cv2.COLOR_BGR2GRAY)
        if roi.shape == (2 * R, 2 * R):
            # práh podle jasu uvnitř stínu (ne podle disku) - značka bývá výrazně tmavší než obloha
            m = (roi > (float(np.percentile(roi, 99.5)) + float(np.median(roi))) / 2).astype(np.uint8)
            n3, _, st3, cen3 = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((5, 5), np.uint8)))
            cand = [k for k in range(1, n3) if st3[k, cv2.CC_STAT_AREA] >= 30]
            if cand:
                k = max(cand, key=lambda k: st3[k, cv2.CC_STAT_AREA])
                bx, by, bw, bh = st3[k, :4]
                out["mark"] = (x0 + bx + (bw - 1) / 2, y0 + by + (bh - 1) / 2)
    return out


# ---------------------------------------------------------------- zobrazení

class ImageView(QWidget):
    zoomRequested = pyqtSignal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 360)
        self.frame = None
        self.zoom = 1.0
        self.pan = QPointF(0, 0)           # posun výřezu vůči optické ose [px snímku]
        self.center = (0.0, 0.0)           # optická osa [px snímku]
        self.circles = []                  # (enabled, radius, thickness, QColor)
        self.reticle = None                # (enabled, style, length, thickness, angle_deg, QColor)
        self.scale = 1.0                   # měřítko geometrie při nenativním rozlišení
        self.status = ""
        self.meas = None                   # výsledek measure() nebo None
        self._drag = None
        self._view = None                  # (x0, y0, k, target QRectF)

    def set_frame(self, frame):
        self.frame = frame
        self.update()

    def wheelEvent(self, ev):
        self.zoomRequested.emit(self.zoom * (1.25 if ev.angleDelta().y() > 0 else 0.8))

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._drag = (ev.pos(), QPointF(self.pan))

    def mouseMoveEvent(self, ev):
        if self._drag and self._view:
            d = ev.pos() - self._drag[0]
            k = self._view[2]
            self.pan = self._drag[1] - QPointF(d.x() / k, d.y() / k)
            self.update()

    def mouseReleaseEvent(self, ev):
        self._drag = None

    def mouseDoubleClickEvent(self, ev):
        self.pan = QPointF(0, 0)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(8, 10, 14))
        if self.frame is None:
            p.setPen(QColor(150, 165, 175))
            p.drawText(self.rect(), Qt.AlignCenter, self.status or "Open the camera to display the live calibration view")
            return
        H, W = self.frame.shape[:2]
        cx, cy = self.center
        # výřez: stejný poměr stran jako snímek, vystředěný na optickou osu + pan
        cw, ch = max(2, int(round(W / self.zoom))), max(2, int(round(H / self.zoom)))
        x0 = int(round(min(max(cx + self.pan.x() - cw / 2, 0), W - cw)))
        y0 = int(round(min(max(cy + self.pan.y() - ch / 2, 0), H - ch)))
        self.pan = QPointF(x0 + cw / 2 - cx, y0 + ch / 2 - cy)      # po ořezu na okraje
        k = min(self.width() / cw, self.height() / ch)
        tw, th = max(1, int(cw * k)), max(1, int(ch * k))
        tx, ty = (self.width() - tw) // 2, (self.height() - th) // 2
        kx, ky = tw / cw, th / ch
        self._view = (x0, y0, k, QRectF(tx, ty, tw, th))

        crop = self.frame[y0:y0 + ch, x0:x0 + cw]
        img = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        img = np.ascontiguousarray(img)
        p.drawImage(tx, ty, QImage(img.data, tw, th, img.strides[0], QImage.Format_BGR888))

        # překryv - stejná geometrie jako ImageView::paintEvent v originálu
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setClipRect(QRectF(tx, ty, tw, th))
        p.setBrush(Qt.NoBrush)
        g = self.scale
        c = QPointF(tx + (cx - x0) * kx, ty + (cy - y0) * ky)
        ks = (kx + ky) * 0.5
        for en, radius, thick, col in self.circles:
            if en:
                p.setPen(QPen(col, max(ks * thick * g, 1.0), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawEllipse(c, radius * g * kx, radius * g * ky)
        if self.reticle and self.reticle[0]:
            _, style, length, thick, angle, col = self.reticle
            p.setPen(QPen(col, max(ks * thick * g, 1.0), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            a, L = math.radians(angle), length * g
            if style == 0:                 # Cross-shaped
                for aa in (a, a + math.pi / 2):
                    d = QPointF(math.cos(aa) * L * kx, math.sin(aa) * L * ky)
                    p.drawLine(c - d, c + d)
            else:                          # Three-vane
                for i in range(3):
                    aa = a + i * 2 * math.pi / 3
                    p.drawLine(c, c + QPointF(math.cos(aa) * L * kx, math.sin(aa) * L * ky))
        if self.meas:                      # naměřené prvky: čárkovaně + křížek ve středu
            def cross(x, y, col, s=7):
                q = QPointF(tx + (x - x0) * kx, ty + (y - y0) * ky)
                p.setPen(QPen(col, 1.5))
                p.drawLine(q - QPointF(s, 0), q + QPointF(s, 0))
                p.drawLine(q - QPointF(0, s), q + QPointF(0, s))
                return q
            for key, col in (("disc", MEAS_COLORS[0]), ("shadow", MEAS_COLORS[1])):
                if self.meas.get(key):
                    x, y, r = self.meas[key]
                    q = cross(x, y, col)
                    p.setPen(QPen(col, 1.2, Qt.DashLine))
                    p.drawEllipse(q, r * kx, r * ky)
            if self.meas.get("mark"):
                cross(*self.meas["mark"], MEAS_COLORS[2], 11)
        p.setClipping(False)
        p.setPen(QColor(255, 255, 255))
        p.drawText(tx + 10, ty + 20, self.status)


# ---------------------------------------------------------------- hlavní okno

class SliderRow(QWidget):
    """Slider + spinbox se společnou hodnotou."""
    valueChanged = pyqtSignal(int)

    def __init__(self, lo, hi, val, step=1):
        super().__init__()
        self.slider, self.spin = QSlider(Qt.Horizontal), QSpinBox()
        for w in (self.slider, self.spin):
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setValue(val)
        self.spin.setFixedWidth(78)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.slider.valueChanged.connect(self.spin.setValue)
        self.spin.valueChanged.connect(self.slider.setValue)
        self.spin.valueChanged.connect(self.valueChanged)

    def value(self):
        return self.spin.value()

    def setValue(self, v):
        self.spin.setValue(int(v))

    def setRange(self, lo, hi):
        self.slider.setRange(lo, hi)
        self.spin.setRange(lo, hi)


class ColorButton(QPushButton):
    changed = pyqtSignal()

    def __init__(self, rgb):
        super().__init__("Select Color")
        self.color = QColor(*rgb)
        self.clicked.connect(self.pick)
        self._paint()

    def _paint(self):
        fg = "#000" if self.color.lightness() > 128 else "#fff"
        self.setStyleSheet(f"background:{self.color.name()}; color:{fg};")

    def set(self, r, g, b):
        self.color = QColor(r, g, b)
        self._paint()
        self.changed.emit()

    def pick(self):
        c = QColorDialog.getColor(self.color, self)
        if c.isValid():
            self.set(c.red(), c.green(), c.blue())


class Section(QWidget):
    """Sbalitelná skupina pravého panelu: klik na záhlaví ji zavře/otevře.
    Stav si pamatuje (QSettings) podle klíče."""
    toggled = pyqtSignal()

    def __init__(self, title, key):
        super().__init__()
        self.key = "sections/" + key
        self.head = QToolButton()
        self.head.setText(title)
        self.head.setCheckable(True)
        self.head.setAutoRaise(True)
        self.head.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.head.setIconSize(QSize(10, 10))
        self.head.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.head.setStyleSheet("QToolButton { font-weight: bold; text-align: left; border: none; padding: 3px 2px; }")
        self.body = QFrame()
        self.body.setObjectName("SectionBody")
        self.body.setFrameShape(QFrame.StyledPanel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.head)
        lay.addWidget(self.body)
        self.head.toggled.connect(self.set_open)
        is_open = QSettings("ocal", "ocal_qt").value(self.key, True, type=bool)
        self.head.setChecked(is_open)
        self.set_open(is_open)

    def set_open(self, on):
        self.body.setVisible(on)
        self.head.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        QSettings("ocal", "ocal_qt").setValue(self.key, on)
        self.toggled.emit()


NIGHT_QSS = """
QWidget { background:#1a090e; color:#d84b68; }
QFrame#SectionBody { border:1px solid #673342; border-radius:6px; }
QPushButton, QComboBox, QSpinBox { background:#35131d; border:1px solid #71384a; border-radius:4px; padding:3px 6px; }
QPushButton:disabled, QSpinBox:disabled { color:#774052; }
QSlider::groove:horizontal { height:5px; background:#4c2732; border-radius:2px; }
QSlider::handle:horizontal { width:14px; margin:-5px 0; border-radius:7px; background:#d84b68; }
"""


class MainWindow(QWidget):
    def __init__(self, cfg_dir, device=None):
        super().__init__()
        self.setWindowTitle("OCAL")
        self.cfg_dir = Path(cfg_dir)
        self.thread, self.native, self.frame_size = None, None, None
        self.dev, self.cam_ctrls = None, {}
        self.center_code = None            # None = střed snímku
        self._meas = {}                    # vyhlazené výsledky měření
        self._seq, self._fps_t, self._fps_n, self._fps = 0, time.time(), 0, 0.0

        self.view = ImageView()
        self.view.zoomRequested.connect(lambda z: self.zoom.setValue(int(round(z * 10))))
        panel = QWidget()
        col = QVBoxLayout(panel)

        # --- Camera
        sec = Section("Camera", "camera")
        gb = sec.body
        f = QFormLayout(gb)
        self.dev_combo, self.res_combo = QComboBox(), QComboBox()
        self.dev_combo.currentIndexChanged.connect(self.fill_resolutions)
        self.open_btn, self.close_btn = QPushButton("Open"), QPushButton("Close")
        self.open_btn.clicked.connect(self.open_camera)
        self.close_btn.clicked.connect(self.close_camera)
        self.close_btn.setEnabled(False)
        self.status = QLabel("Not Open")
        row = QHBoxLayout()
        row.addWidget(self.open_btn)
        row.addWidget(self.close_btn)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.fill_devices)
        row.addWidget(refresh)
        f.addRow("Device", self.dev_combo)
        f.addRow("Resolution", self.res_combo)
        f.addRow(row)
        f.addRow("Status", self.status)
        col.addWidget(sec)

        # --- Reticle
        sec = Section("Reticle Settings", "reticle")
        gb = sec.body
        f = QFormLayout(gb)
        self.ret_en = QCheckBox("Enable")
        self.ret_en.setChecked(True)
        self.ret_style = QComboBox()
        self.ret_style.addItems(["Cross-shaped", "Three-vane"])
        self.ret_len = SliderRow(1, 4000, RETICLE_DEFAULT[0])
        self.ret_thick = SliderRow(1, 30, RETICLE_DEFAULT[1])
        self.ret_angle = SliderRow(-1800, 1800, RETICLE_DEFAULT[2])     # desetiny stupně
        self.ret_color = ColorButton(RETICLE_DEFAULT[3])
        f.addRow(self.ret_en, self.ret_color)
        f.addRow("Style", self.ret_style)
        f.addRow("Length", self.ret_len)
        f.addRow("Thickness", self.ret_thick)
        f.addRow("Angle [0.1°]", self.ret_angle)
        col.addWidget(sec)

        # --- Circles
        self.circ = []
        for i, (r, t, rgb) in enumerate(CIRCLE_DEFAULTS):
            sec = Section(f"Circle {i + 1} Settings", f"circle{i + 1}")
            gb = sec.body
            f = QFormLayout(gb)
            en = QCheckBox("Enable")
            en.setChecked(True)
            rad, thick, color = SliderRow(1, 4000, r), SliderRow(1, 30, t), ColorButton(rgb)
            f.addRow(en, color)
            f.addRow("Radius", rad)
            f.addRow("Thickness", thick)
            col.addWidget(sec)
            self.circ.append((en, rad, thick, color))

        # --- Camera parameters (naplní se po otevření kamery)
        sec = Section("Camera Parameters", "camparams")
        self.cam_gb = sec.body
        self.cam_form = QFormLayout(self.cam_gb)
        self.night = QCheckBox("Night Mode")
        self.night.toggled.connect(lambda on: QApplication.instance().setStyleSheet(NIGHT_QSS if on else ""))
        self.zoom = SliderRow(10, MAX_ZOOM * 10, 10)                   # desetiny
        self.zoom.valueChanged.connect(self.sync_overlay)
        self.cam_form.addRow(self.night)
        self.cam_form.addRow("Zoom [0.1x]", self.zoom)
        col.addWidget(sec)

        # --- Center
        sec = Section("Center Settings", "center")
        gb = sec.body
        f = QFormLayout(gb)
        self.cx, self.cy = QSpinBox(), QSpinBox()
        for s in (self.cx, self.cy):
            s.setRange(0, 9999)
        self.off_en = QCheckBox("Enable Center Offset")
        self.off_x, self.off_y = SliderRow(-200, 200, 0), SliderRow(-200, 200, 0)
        save_c = QPushButton("Save Center Code")
        save_c.clicked.connect(self.save_center)
        row = QHBoxLayout()
        row.addWidget(self.cx)
        row.addWidget(self.cy)
        row.addWidget(save_c)
        f.addRow("Center Code", row)
        f.addRow(self.off_en)
        f.addRow("Offset X", self.off_x)
        f.addRow("Offset Y", self.off_y)
        col.addWidget(sec)

        # --- Measurement
        sec = Section("Measurement (offset from axis, px)", "measure")
        gb = sec.body
        f = QFormLayout(gb)
        self.meas_en = QCheckBox("Measure centres")
        self.meas_en.toggled.connect(self.reset_measure)
        f.addRow(self.meas_en)
        self.meas_lbl = {}
        for (key, name), mc in zip(MEAS_NAMES, MEAS_COLORS):
            lbl = QLabel("--")
            lbl.setStyleSheet("font-family: monospace;")
            lbl.setMinimumWidth(330)
            title = QLabel(name)
            title.setStyleSheet(f"color: {mc.name()}; font-weight: bold;")
            f.addRow(title, lbl)
            self.meas_lbl[key] = lbl
        col.addWidget(sec)

        # --- Parameters
        sec = Section("Parameters", "params")
        gb = sec.body
        row = QHBoxLayout(gb)
        for text, fn in (("Save Parameters", self.save_params), ("Load Parameters", self.load_params),
                         ("Import...", self.import_file), ("Snapshot", self.snapshot)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        col.addWidget(sec)
        col.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll, self.panel = scroll, panel
        self.fit_panel()
        lay = QHBoxLayout(self)
        lay.addWidget(self.view, 1)
        lay.addWidget(scroll)

        # každá změna ovládacího prvku -> překreslit překryv
        for w in [self.ret_len, self.ret_thick, self.ret_angle, self.off_x, self.off_y] + \
                 [x for c in self.circ for x in c[1:3]]:
            w.valueChanged.connect(self.sync_overlay)
        for w in [self.ret_en, self.off_en] + [c[0] for c in self.circ]:
            w.toggled.connect(self.sync_overlay)
        for w in [self.ret_color] + [c[3] for c in self.circ]:
            w.changed.connect(self.sync_overlay)
        self.ret_style.currentIndexChanged.connect(self.sync_overlay)
        self.cx.valueChanged.connect(self.sync_overlay)
        self.cy.valueChanged.connect(self.sync_overlay)

        self.fill_devices(device)
        self.load_params(quiet=True)
        self.sync_overlay()
        self.startTimer(15)

    def fit_panel(self):
        """Šířka pravého panelu podle obsahu (mění se po načtení ovladačů kamery)."""
        bar = self.scroll.verticalScrollBar().sizeHint().width()
        self.scroll.setFixedWidth(max(self.scroll.minimumWidth(), self.panel.sizeHint().width() + bar + 12))

    # ---- zařízení
    def fill_devices(self, prefer=None):
        self.dev_combo.clear()
        for dev, name, native in list_cameras():
            self.dev_combo.addItem(f"{name} ({dev})" + ("" if native else "  [not OCAL]"), (dev, native))
            if prefer == dev:
                self.dev_combo.setCurrentIndex(self.dev_combo.count() - 1)
        if not self.dev_combo.count():
            self.status.setText("No supported OCAL camera detected")

    def fill_resolutions(self):
        self.res_combo.clear()
        data = self.dev_combo.currentData()
        if not data:
            return
        dev, native = data
        sizes = list_sizes(dev)
        if native and native not in sizes:
            sizes.insert(0, native)
        for s in sorted(sizes, key=lambda s: (s != native, -s[0] * s[1])):
            self.res_combo.addItem(f"{s[0]} x {s[1]}" + ("  (native)" if s == native else ""), s)

    def open_camera(self):
        data, size = self.dev_combo.currentData(), self.res_combo.currentData()
        if not data or not size:
            QMessageBox.warning(self, "Camera Error", "No supported OCAL camera was detected.")
            return
        self.close_camera()
        self.dev, native = data
        # Obsazenou kameru (jiná instance, jiný program) poznat hned - jinak by čtení
        # snímků viselo desítky sekund na timeoutech ovladače.
        try:
            r = subprocess.run(["v4l2-ctl", "-d", self.dev, f"--set-fmt-video=width={size[0]},height={size[1]},"
                                "pixelformat=MJPG"], capture_output=True, text=True, timeout=3)
            if "busy" in (r.stdout + r.stderr).lower():
                self.status.setText("Camera is in use by another program")
                QMessageBox.warning(self, "Camera Error", f"{self.dev} is in use by another program "
                                    "(another OCAL window?). Close it and press Open again.")
                return
        except (OSError, subprocess.TimeoutExpired):
            pass
        self.native = native or size
        self.status.setText("Waiting for first frame...")
        self.thread = CaptureThread(self.dev, size)
        self.thread.opened.connect(self.on_opened)
        self.thread.failed.connect(self.on_failed)
        self.thread.start()
        self.open_btn.setEnabled(False)
        self.close_btn.setEnabled(True)

    def close_camera(self):
        if self.thread:
            self.thread.stop()
            self.thread = None
        self.view.set_frame(None)
        self.frame_size = None
        self.status.setText("Not Open")
        self.open_btn.setEnabled(True)
        self.close_btn.setEnabled(False)

    def on_failed(self, msg):
        self.close_camera()
        self.status.setText(msg)
        QMessageBox.warning(self, "Camera Error", msg)

    def on_opened(self, w, h):
        self.frame_size = (w, h)
        txt = f"Open: {w} x {h}"
        if (w, h) != self.native:
            txt += f"  (mismatch: native {self.native[0]} x {self.native[1]}, geometry scaled)"
        self.status.setText(txt)
        self.build_camera_controls()
        self.sync_overlay()

    # ---- parametry kamery (V4L2)
    def build_camera_controls(self):
        while self.cam_form.rowCount() > 2:            # ponechat Night Mode + Zoom
            self.cam_form.removeRow(2)
        self.cam_ctrls = list_controls(self.dev)
        c = self.cam_ctrls
        names = lambda *n: next((x for x in n if x in c), None)
        exp, auto_exp = names("exposure_time_absolute", "exposure_absolute"), names("auto_exposure", "exposure_auto")
        foc, auto_foc = names("focus_absolute"), names("focus_automatic_continuous", "focus_auto")
        self._rows = {}

        def slider(label, name):
            if not name:
                return None
            row = SliderRow(c[name]["min"], c[name]["max"], c[name].get("value", c[name]["min"]), c[name].get("step", 1))
            row.valueChanged.connect(lambda v, n=name: self.set_ctrl(n, v))
            self.cam_form.addRow(label, row)
            self._rows[name] = row
            return row

        def auto(pos, label, name, on, off, row, row_name):
            """Zaškrtávátko auto režimu; při vypnutí znovu pošle ruční hodnotu."""
            if not name:
                return
            cb = QCheckBox(label)
            cb.setChecked(c[name].get("value") == on)
            if row:
                row.setEnabled(not cb.isChecked())

            def toggled(state):
                self.set_ctrl(name, on if state else off)
                if row:
                    row.setEnabled(not state)
                    if not state:
                        self.set_ctrl(row_name, row.value())
            cb.toggled.connect(toggled)
            self.cam_form.insertRow(pos, cb)

        slider("Brightness", names("brightness"))
        f_row = slider("Focus", foc)
        slider("Gain", names("gain"))
        e_row = slider("Exposure", exp)
        # "More Settings": ostatní číselné ovladače UVC (gamma, kontrast, ...)
        used = set(self._rows) | {auto_exp, auto_foc}
        for name, ctl in c.items():
            if name not in used and ctl["type"] == "int" and "min" in ctl and "max" in ctl:
                slider(name.replace("_", " ").capitalize(), name)
        self.fit_panel()
        auto(2, "Auto Exposure", auto_exp, 3, 1, e_row, exp)      # UVC: 3 = auto, 1 = manual
        auto(2, "Auto Focus", auto_foc, 1, 0, f_row, foc)

    def set_ctrl(self, name, value):
        if self.dev and name:
            v4l2(self.dev, "-c", f"{name}={int(value)}")

    # ---- překryv
    def center(self):
        """Optická osa v pixelech aktuálního snímku."""
        if not self.frame_size:
            return 0.0, 0.0
        g = self.frame_size[0] / self.native[0]
        ox = self.off_x.value() if self.off_en.isChecked() else 0
        oy = self.off_y.value() if self.off_en.isChecked() else 0
        return (self.cx.value() + ox) * g, (self.cy.value() + oy) * g

    def sync_overlay(self, *_):
        v = self.view
        v.zoom = self.zoom.value() / 10
        v.center = self.center()
        v.scale = self.frame_size[0] / self.native[0] if self.frame_size else 1.0
        v.circles = [(en.isChecked(), rad.value(), th.value(), col.color) for en, rad, th, col in self.circ]
        v.reticle = (self.ret_en.isChecked(), self.ret_style.currentIndex(), self.ret_len.value(),
                     self.ret_thick.value(), self.ret_angle.value() / 10, self.ret_color.color)
        v.update()

    def timerEvent(self, _):
        t = self.thread
        if not t or t.frame is None or t.seq == self._seq:
            return
        self._fps_n += t.seq - self._seq
        self._seq = t.seq
        now = time.time()
        if now - self._fps_t >= 1:
            self._fps, self._fps_n, self._fps_t = self._fps_n / (now - self._fps_t), 0, now
        cx, cy = self.center()
        self.view.status = f"Zoom {self.view.zoom:.1f}x   FPS {self._fps:.0f}   axis {cx:.0f}, {cy:.0f}"
        if self.meas_en.isChecked():
            self.update_measure(t.frame, cx, cy)
        self.view.set_frame(t.frame)

    def reset_measure(self, *_):
        self._meas = {}
        self.view.meas = None
        for lbl in self.meas_lbl.values():
            lbl.setText("--")
        self.view.update()

    def update_measure(self, frame, cx, cy):
        """Změří středy, vyhladí je (EMA) a ukáže odchylky od osy: +x vpravo, +y dolů."""
        try:
            raw = measure(frame, (cx, cy))
        except cv2.error:
            return
        for key, lbl in self.meas_lbl.items():
            new, old = raw[key], self._meas.get(key)
            if new is None:
                self._meas.pop(key, None)
                lbl.setText("not found")
                continue
            new = np.array(new, float)
            # skok (točení šroubem, jiný prvek) -> začít znovu, jinak průměrovat šum
            cur = new if old is None or np.abs(new[:2] - old[:2]).max() > 4 else old + 0.25 * (new - old)
            self._meas[key] = cur
            dx, dy = cur[0] - cx, cur[1] - cy
            lbl.setText(f"x{dx:+6.1f} y{dy:+6.1f} |{math.hypot(dx, dy):4.1f}|" + (f" r{cur[2]:.0f}" if len(cur) > 2 else ""))
        self.view.meas = {k: tuple(v) for k, v in self._meas.items()}

    # ---- konfigurace (formát shodný s Windows verzí)
    def params_tokens(self):
        t = []
        for _, rad, th, _ in self.circ:
            t += [rad.value(), th.value()]
        t += [self.ret_len.value(), self.ret_thick.value(), self.ret_angle.value()]
        for *_, col in self.circ:
            t += [col.color.red(), col.color.green(), col.color.blue()]
        rc = self.ret_color.color
        t += [rc.red(), rc.green(), rc.blue(), self.ret_style.currentIndex()]
        t += [int(en.isChecked()) for en, *_ in self.circ]
        t += [int(self.ret_en.isChecked()), self.off_x.value(), self.off_y.value(), int(self.off_en.isChecked())]
        return t

    def apply_tokens(self, t):
        """29 hodnot = config4k.txt, 16 hodnot = config1k.txt (bez barev a stylu)."""
        if len(t) not in (16, 29):
            raise ValueError(f"expected 16 or 29 numbers, got {len(t)}")
        for i, (_, rad, th, _) in enumerate(self.circ):
            if t[2 * i] > 0:
                rad.setValue(t[2 * i])
            if t[2 * i + 1] > 0:
                th.setValue(t[2 * i + 1])
        if t[6] > 0:
            self.ret_len.setValue(t[6])
        if t[7] > 0:
            self.ret_thick.setValue(t[7])
        self.ret_angle.setValue(t[8])
        rest = t[9:]
        if len(t) == 29:
            for i, (*_, col) in enumerate(self.circ):
                col.set(*t[9 + 3 * i:12 + 3 * i])
            self.ret_color.set(*t[18:21])
            self.ret_style.setCurrentIndex(min(max(t[21], 0), 1))
            rest = t[22:]
        for (en, *_), v in zip(self.circ, rest[:3]):
            en.setChecked(bool(v))
        self.ret_en.setChecked(bool(rest[3]))
        self.off_x.setValue(rest[4])
        self.off_y.setValue(rest[5])
        self.off_en.setChecked(bool(rest[6]))

    def set_center(self, x, y):
        self.cx.setValue(x)
        self.cy.setValue(y)

    def default_center(self):
        data = self.dev_combo.currentData()
        n = (data and data[1]) or (3264, 2448)
        return n[0] // 2, n[1] // 2

    def save_params(self):
        self.cfg_dir.mkdir(parents=True, exist_ok=True)
        (self.cfg_dir / "config4k.txt").write_text(" ".join(map(str, self.params_tokens())) + "\n")
        self.status.setText("Parameters saved.")

    def save_center(self):
        self.cfg_dir.mkdir(parents=True, exist_ok=True)
        (self.cfg_dir / "focus.txt").write_text(f"{self.cx.value()} {self.cy.value()}\n")
        self.status.setText("Center code saved to focus.txt.")

    def load_params(self, quiet=False):
        try:
            self.apply_tokens([int(x) for x in (self.cfg_dir / "config4k.txt").read_text().split()])
        except (OSError, ValueError) as e:
            if not quiet and not isinstance(e, FileNotFoundError):
                QMessageBox.warning(self, "OCAL", f"config4k.txt: {e}")
        try:
            x, y = [int(v) for v in (self.cfg_dir / "focus.txt").read_text().split()[:2]]
            self.set_center(x, y)
        except (OSError, ValueError):
            self.set_center(*self.default_center())

    def import_file(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Import config4k.txt / config1k.txt / focus.txt",
                                            str(Path.home()), "Text (*.txt);;All (*)")
        if not fn:
            return
        try:
            t = [int(x) for x in Path(fn).read_text().split()]
            if len(t) == 2:
                self.set_center(*t)
                self.status.setText("Center code imported - press Save Center Code to keep it.")
            else:
                self.apply_tokens(t)
                self.status.setText("Parameters imported - press Save Parameters to keep them.")
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "OCAL", f"Cannot import {fn}: {e}")

    def snapshot(self):
        if not self.thread or self.thread.frame is None:
            return
        base = time.strftime("ocal_%Y%m%d_%H%M%S")
        cv2.imwrite(base + "_raw.png", self.thread.frame)
        self.view.grab().save(base + "_view.png")
        self.status.setText(f"Saved {base}_raw.png / _view.png")

    def closeEvent(self, ev):
        self.close_camera()
        ev.accept()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-d", "--device", help="např. /dev/video0 (výchozí: první nalezený OCAL)")
    ap.add_argument("--config-dir", default=Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "ocal")
    ap.add_argument("--center", nargs=2, type=int, metavar=("X", "Y"),
                    help="Center Code vašeho kusu; uloží se do focus.txt")
    ap.add_argument("--open", action="store_true", help="rovnou otevřít kameru")
    ap.add_argument("--zoom", type=float, help="počáteční přiblížení, např. 5")
    args = ap.parse_args()

    app = QApplication(sys.argv[:1])
    win = MainWindow(args.config_dir, args.device)
    if args.center:
        win.set_center(*args.center)
        win.save_center()
    win.resize(1500, 950)
    win.show()
    if args.zoom:
        win.zoom.setValue(int(round(args.zoom * 10)))
    if args.open:
        win.open_camera()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
