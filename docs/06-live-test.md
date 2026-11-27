# Live test on the Mac

Written 27 Nov 2026. A first look at whether the network works on a real camera. It is a smoke test, not a result: nothing here goes into the results tables. The real-photo test set (`02-plan.md`, phase D) comes later, with printed markers and hand-clicked corners.

## 1. What you need

| Thing | Where it comes from |
|---|---|
| The code | `git pull` on the Mac, or a fresh clone |
| The weights, `runs/v0/best.pt` (22 MB) | Not in git. Copy it from the PC: cloud drive, USB stick, or attach it to a GitHub release and download it |
| A practice image on the phone | Made on the Mac by `scripts/22_marker_sheets.py`, then AirDrop to the phone |
| The print sheet (later) | `outputs/markers/aruco_4x4_50_a4.pdf`, 3 pages, made by the same script |

## 2. Set up (once)

```
git clone https://github.com/Ghost159915/blackswan-aruco.git     # or: cd into the project and git pull
cd blackswan-aruco
python3 -m venv BlackswanSpace                                   # skip if the env is already there
source BlackswanSpace/bin/activate
pip install -r requirements.txt
pip install torch
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
mkdir -p runs/v0                                                 # then put best.pt in runs/v0/
```

The last check should print `True`: `mps` is the Mac's graphics chip, and the script picks it by itself.

**If `pip install -r requirements.txt` says it can't find `numpy==2.5.5`:** the Mac's own `python3` is version 3.9, and that numpy needs Python 3.12 or newer. For this live test an older numpy is fine. Run these instead and carry on:

```
python -m pip install --upgrade pip
pip install numpy==2.0.2 opencv-python==5.1.0.95
pip install torch
```

Checked on Python 3.9 with numpy 2.0.2, the same OpenCV and torch 2.8: both scripts give the same output as on the PC. For anything that goes into the results tables, make the env with Python 3.12 so the pinned versions install as they are.

## 3. Check it without the camera

```
python scripts/22_marker_sheets.py
python scripts/21_live.py --image outputs/markers/phone_multi.png --big
```

The second command should print `cnn read [0, 1, 2, 3, 4, 5, 6]` and the same list for OpenCV, and save a picture to `outputs/live/`. If it does, the code, the weights and PyTorch all work, and anything that goes wrong later is the camera.

Run it again without `--big` and the CNN reads only `[3, 4, 5, 6]`. That is the size limit in section 6, not a bug.

## 4. Get the phone ready

1. AirDrop `outputs/markers/phone_multi.png` and `phone_single.png` to the iPhone and open one in Photos.
2. Screen brightness up. Auto-Lock to Never for now (Settings, Display & Brightness).
3. Keep the white area round the markers on screen. Don't zoom in so far that it's cut off.

## 5. Run it

```
python scripts/21_live.py
```

- **The first time, macOS asks to let the terminal use the camera.** Allow it, then quit the terminal and open it again. If you missed the question: System Settings, Privacy & Security, Camera.
- **Click the window before pressing keys.**
- **Left is OpenCV (orange), right is the CNN (green).** A number is the id that was read. The red dot is the marker's own top-left corner. A thin grey outline on the right is a marker the network found but could not read.
- **The picture is not mirrored**, unlike FaceTime. A mirrored marker is a different pattern and can't be read.
- **Turn off video effects.** While the camera is on, click the green camera icon in the menu bar and switch off Portrait, Studio Light and Center Stage. They blur or re-crop the picture.

| Key | What it does |
|---|---|
| `r` | Switch the reader: soft (new) or adaptive (the detector's reader today) |
| `p` | Big markers: the network also looks at the picture at half and quarter size |
| `d` | Dark half: a hard shadow edge down the middle |
| `k` | Blinds: striped shadow |
| `b` / `n` | Blur / noise |
| `c` | Clear all effects |
| `s` | Save this frame to `outputs/live/` (the camera's own picture and what the window showed) |
| `q` | Quit, and print how many markers each detector read per frame |

Other options: `--weights runs/v1/best.pt`, `--camera 1`, `--record outputs/live/demo.mp4`, `--device cpu`.

## 6. Two things to know before you judge it

- **Size limit.** The network trained on markers 14 to 220 px wide. Measured on v0: it finds a clean marker up to 250 px wide and nothing from 270 px. In a 1280x720 picture that is a marker about a third of the picture's height. So hold the phone back, or press `p`.
- **A phone screen is a light.** A real shadow doesn't darken it, so use `d` and `k` for shadows today. Real shadows need the printed sheet. Up close the camera can also see the screen's pixel grid as wavy bands (moire); note it if you see it.

Expect v0 to do badly with `k`: it never trained on blinds. v1 should fix that, so `k` is a good live check of v1.

## 7. The test

Press `s` at each step, so there is a record. Use `phone_multi.png` unless the step says otherwise.

| # | Do this | Look for |
|---|---|---|
| 1 | Phone flat to the camera at about 30, 60 and 100 cm | How many of the 7 markers each side reads at each distance |
| 2 | Tilt the phone about 30 degrees, then about 60 | Where each side loses the markers |
| 3 | Turn the phone slowly through a full circle, flat to the camera | The red dot stays on the same corner of each marker |
| 4 | Cover part of the big marker with a finger | The CNN should keep it longer than OpenCV |
| 5 | Shake the phone gently | Which side copes with motion blur |
| 6 | Press `d`, then `k`, then `b`, one at a time | Who copes; with `d` and `k`, press `r` to compare the two readers |
| 7 | `phone_single.png`, bring it close until the CNN loses it, then press `p` | Roughly how big the marker is when it drops out, and that `p` brings it back |
| 8 | No marker: point the camera at a bookshelf, a keyboard, a window | Any green or orange outline with a number is a false alarm |
| 9 | Dim the room lights | Anything that changes |

## 8. What to write down

For each step: read by OpenCV, read by the CNN, anything odd. Then the two lines printed when you quit. That goes in the session note, and the saved frames stay in `outputs/live/` for later.

**What the result means.** If the CNN reads the markers in steps 1 to 3 about as well as OpenCV, the synthetic training carries over at least roughly, and the plan continues as written. If it finds little or nothing on a clean, well-lit phone screen, that is the most important finding of the week: save 20 frames, and the next step is to work out what real pictures have that the generator lacks.

## 9. If something goes wrong

| What you see | Try |
|---|---|
| `camera 0 didn't open`, or the window shows the iPhone's view | `--camera 1`. Or switch off Continuity Camera on the iPhone (Settings, General, AirPlay & Continuity) |
| The window is black | The camera permission (section 5), then restart the terminal |
| An error that mentions `mps` | `--device cpu`. Slower, still fine for this test |
| `No such file` for `best.pt` | The weights aren't in `runs/v0/`. See section 1 |
| `No matching distribution found for numpy==2.5.5` | The env uses Python 3.9. See the note at the end of section 2 |
| Keys do nothing | Click the window first |
| Nothing is found although the marker is large and clear | It is too large. Hold it further away, or press `p` (section 6) |
