# ocal

Linux viewer for OCAL electronic collimators (telescope collimation cameras).
An unofficial replacement for the Windows program OcalQt 5.0; not affiliated
with or endorsed by the manufacturer.

Tested with an OCAL 2 (`ocal2`, 3264x2448, 15 fps). Other OCAL models are
recognised by device name but have not been tested.

## Programs

- `ocal_qt.py` - the main program (PyQt5): live view, 3 circles, cross or
  three-vane reticle, zoom, V4L2 camera controls, Center Code and centre offset,
  night mode, snapshots, and measurement of the centres of the disc, secondary
  shadow and centre mark in a Newtonian view.
- `ocal.py` - a simpler OpenCV-only viewer for any UVC camera, with keyboard
  control and a rotation calibration of the optical axis.

## Install (Debian/Ubuntu)

    sudo apt install python3-pyqt5 python3-opencv v4l-utils

## Run

    ./ocal_qt.py --open                      # first OCAL found
    ./ocal_qt.py --open --center X Y         # set and save your Center Code
    ./ocal_qt.py --help

    ./ocal.py -d /dev/video0                 # press h for key help

## Center Code

The Center Code is the position of the optical axis in pixels of the full-size
frame, and is different for every unit. Find yours by serial number in
`center_codes_ocal2-3.csv` (`serial,x,y`) and pass it with `--center`, or enter
it under *Center Settings* and press *Save Center Code*.

The table was converted from the manufacturer's spreadsheet "OCAL2.0-3.0 Center
Calibration Code" at <https://www.ocalworld.com/en/software-download.html>.
It is the manufacturer's data, included for convenience, and is not covered by
this repository's licence. Always verify the code against the manufacturer's
current data.

## Configuration

`ocal_qt.py` stores `config4k.txt` and `focus.txt` in `~/.config/ocal/`, in the
same format as the Windows program. Existing Windows files can be loaded with
*Import...*. `ocal.py` uses `~/.config/ocal-collimator.json`.

## License

The code is licensed under GPL-3.0; see [LICENSE](LICENSE).
