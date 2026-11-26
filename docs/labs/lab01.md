# Lab 1: Images, Pixels and Cameras

> **Local cache** extracted from `https://ahmedabdalmontalib.github.io/computational-perception-labs/#/lab/1`.
> **Source of truth:** Always verify against the live website as the final reference.

## Tip
Needs a camera: a webcam, or a phone used as one.

## Code (`lab01_selfie_studio.py`)
```python
# Lab 1 - Selfie studio
# Keys: 1 normal, 2 gray, 3 negative, 4 no blue, 5 red channel, s snapshot, q quit
# Prepared by Dr. Ahmed M. AbdAl-Montalib

import cv2
from datetime import datetime

FILTERS = {"1": "normal", "2": "gray", "3": "negative", "4": "no blue", "5": "red channel"}
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open camera. Check connection and permissions.")
    raise SystemExit

choice, count = "1", 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame.")
        break

    frame = cv2.flip(frame, 1)

    if choice == "2":
        frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    elif choice == "3":
        frame = 255 - frame
    elif choice == "4":
        frame[:, :, 0] = 0
    elif choice == "5":
        red = frame[:, :, 2]
        frame = cv2.merge([red, red, red])

    h, w = frame.shape[:2]
    b, g, r = frame[h // 2, w // 2]
    cv2.circle(frame, (w // 2, h // 2), 6, (0, 215, 255), 2)
    cv2.putText(frame, f"B {b} G {g} R {r}", (w // 2 + 12, h // 2 + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)
    cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.putText(frame, f"{FILTERS[choice]}   {datetime.now():%H:%M:%S}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imshow("Lab 1 - Selfie Studio", frame)

    key = chr(cv2.waitKey(1) & 0xFF)
    if key in FILTERS:
        choice = key
    elif key == "s":
        count += 1
        filename = f"selfie_{count}.png"
        cv2.imwrite(filename, frame)
        print(f"Saved {filename}")
    elif key == "q":
        break

cap.release()
cv2.destroyAllWindows()
print("Selfie studio closed.")
```
