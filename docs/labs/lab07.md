# Lab 7: Facial Expressions

> **Local cache** extracted from `https://ahmedabdalmontalib.github.io/computational-perception-labs/#/lab/7`.
> **Source of truth:** Always verify against the live website as the final reference.

## Tip
The photo is saved by itself, as group_1.png, ... Without a camera it plays the lab's video, smiles.mp4.

## Code (`lab07_smile_shutter.py`)
```python
# Lab 7 - Smile shutter
# Keys: q quit. Photograph only people who agreed.
# Prepared by Dr. Ahmed M. AbdAl-Montalib

from collections import deque

import cv2
import numpy as np

from face_expressions import NAMES, expressions
from face_tools import draw_face
from video_source import FileSource

# Start camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No camera: using the lab's smiles.mp4")
    cap = FileSource("smiles.mp4")

# Settings
happy = NAMES.index("happy")
history = deque(maxlen=8)
count = 0
photos = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    photo = frame.copy()
    faces = expressions(frame)

    # Calculate average smile (other faces in view: start the average again)
    if history and len(history[-1]) != len(faces):
        history.clear()
    history.append([p[happy] for f, n, s, p in faces])
    avg = np.mean(history, axis=0)

    smiles = 0

    for (face, name, score, probs), value in zip(faces, avg):
        color = (0, 255, 0) if value >= 0.6 else (0, 0, 255)
        draw_face(frame, face, name, color)

        if value >= 0.6:
            smiles += 1

    # Take group photo
    if len(faces) > 0 and smiles == len(faces):
        count += 1
    else:
        count = 0

    if count == 12:
        photos += 1
        cv2.imwrite(f"group_{photos}.png", photo)
        print("Photo saved!")

    # Show result
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (30, 30, 30), -1)
    cv2.putText(frame, f"Smiles: {smiles}/{len(faces)}  Photos: {photos}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2)

    cv2.imshow("Smile Shutter", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```
