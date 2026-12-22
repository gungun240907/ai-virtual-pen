# AI Virtual Pen

Draw in mid-air using your webcam. A real-time hand-tracking application that uses **MediaPipe Hands** to detect your index finger tip and draws on a persistent canvas with **OpenCV**.

## How it works

- Detects hand landmarks via `hand_landmarker.task` with MediaPipe Hands
- Tracks landmark 8 (index fingertip) and landmark 12 (middle fingertip)
- **Selection / hover mode:** index and middle tips closer than 40 px pauses drawing and resets anchors so no stray lines appear
- **Draw mode:** moving the index tip draws continuous strokes with `cv2.line()` on a persistent canvas

## Setup

```bash
pip install -r requirements.txt
python app.py
```

## Controls

| Key | Action |
| --- | --- |
| `q` | Quit |
| `c` | Clear the canvas |

## Stack

Python · MediaPipe · OpenCV · NumPy
