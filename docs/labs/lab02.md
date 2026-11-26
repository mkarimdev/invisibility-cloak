# Lab 2: Colour and Shapes

> **Local cache** extracted from `https://ahmedabdalmontalib.github.io/computational-perception-labs/#/lab/2`.
> **Source of truth:** Always verify against the live website as the final reference.

## Tip
Hold the pen on the small circle in the middle, then press t. It starts with blue, which also follows blue clothes.

## Code (`lab02_air_painter.py`)
```python
# Lab 2 - Air painter
# Keys: t take the pen's colour, c clear, q quit
# Prepared by Dr. Ahmed M. AbdAl-Montalib

import cv2
import numpy as np

low = (100, 100, 60)
high = (130, 255, 255)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open the camera.")
    raise SystemExit

canvas = None
previous_center = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, low, high)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    center = None

    if contours:
        contour = max(contours, key=cv2.contourArea)
        moments = cv2.moments(contour)

        if moments["m00"] > 300:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
            center = (cx, cy)

    if center is not None and previous_center is not None:
        cv2.line(canvas, previous_center, center, (0, 0, 255), 8)

    previous_center = center

    output = frame.copy()
    painted = canvas.any(axis=2)
    output[painted] = canvas[painted]

    if center is not None:
        cv2.circle(output, center, 7, (0, 0, 255), -1)

    h, w = frame.shape[:2]
    cv2.circle(output, (w // 2, h // 2), 8, (255, 150, 0), 2)   # hold the pen here, press t

    cv2.imshow("Air Painter", output)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("c"):
        canvas[:] = 0
        previous_center = None
    elif key == ord("t"):                       # the pen's colour: the hue in the middle, +- 10
        hue = int(hsv[h // 2, w // 2, 0])
        low = (max(hue - 10, 0), 100, 60)
        high = (min(hue + 10, 179), 255, 255)
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```
