# Lab 4: Neural Networks for Images

> **Local cache** extracted from `https://ahmedabdalmontalib.github.io/computational-perception-labs/#/lab/4`.
> **Source of truth:** Always verify against the live website as the final reference.

## Tip
Without a camera it plays the lab's video, objects.mp4.

## Code (`lab04_scavenger_hunt.py`)
```python
# Lab 4 - Scavenger hunt
# Keys: r start again, q quit
# Prepared by Dr. Ahmed M. AbdAl-Montalib

import cv2

from classifier import classify
from video_source import FileSource

# Objects to find
hunt = ["coffee mug", "banana", "computer keyboard", "teddy", "water bottle"]

# Open camera
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("No camera: using the lab's objects.mp4")
    camera = FileSource("objects.mp4")

found = []
last = ""
count = 0

while True:
    ok, frame = camera.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)

    # Predict the object
    name, confidence = classify(frame, top=1)[0]

    # Check repeated predictions
    if name == last:
        count += 1
    else:
        count = 1
    last = name

    # Check if an object is found
    if name in hunt and name not in found and confidence >= 0.50 and count >= 10:
        found.append(name)
        print("Found:", name)

    # Show prediction, on a dark box so that the text can be read
    cv2.rectangle(frame, (0, 0), (300, 245), (30, 30, 30), -1)
    cv2.putText(frame, f"{name}: {confidence:.0%}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Show scavenger hunt list
    for i, item in enumerate(hunt):
        mark = "[X]" if item in found else "[ ]"
        color = (0, 255, 0) if item in found else (255, 255, 255)
        cv2.putText(frame, mark + " " + item, (10, 70 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if len(found) == len(hunt):
        cv2.putText(frame, "ALL FOUND!", (10, 232),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Scavenger Hunt", frame)
    key = cv2.waitKey(1) & 0xFF

    # Press R to restart or Q to quit
    if key == ord("r"):
        found = []
        last = ""
        count = 0
    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
```
