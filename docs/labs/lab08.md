# Lab 8: Segmentation

> **Local cache** extracted from `https://ahmedabdalmontalib.github.io/computational-perception-labs/#/lab/8`.
> **Source of truth:** Always verify against the live website as the final reference.

## Tip
Without a camera it uses the lab's photo.

## Code (`lab08_background_studio.py`)
```python
# Lab 8 - Background studio
# Keys: b next background, m show the mask, q quit
# Prepared by Dr. Ahmed M. AbdAl-Montalib

from collections import deque

import cv2
import numpy as np

from segment_tools import person_prob
from video_source import FileSource

# Load backgrounds
space = cv2.imread("photos/space.jpg")
rocket = cv2.imread("photos/rocket.jpg")

# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No camera: using the lab's photos/photo.jpg")
    cap = FileSource("photos/photo.jpg")

# Settings
backgrounds = ["Blur", "Space", "Rocket", "Color"]
choice = 0
show_mask = False
history = deque(maxlen=4)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # Get person mask
    history.append(person_prob(frame))
    mask = np.mean(history, axis=0)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    alpha = mask[:, :, None]

    # Select background
    if choice == 0:
        back = cv2.GaussianBlur(frame, (51, 51), 0)
    elif choice == 1:
        back = cv2.resize(space, (w, h))
    elif choice == 2:
        back = cv2.resize(rocket, (w, h))
    else:
        back = np.full_like(frame, (90, 160, 40))

    # Mix person and background
    result = (alpha * frame + (1 - alpha) * back).astype("uint8")

    if show_mask:
        result = cv2.cvtColor(
            (alpha * 255).astype("uint8"),
            cv2.COLOR_GRAY2BGR
        )

    # Show what is selected
    text = "Mask" if show_mask else "Background: " + backgrounds[choice]
    cv2.rectangle(result, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.putText(result, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Background Studio", result)

    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF

    if key == ord("b"):
        choice = (choice + 1) % len(backgrounds)
    elif key == ord("m"):
        show_mask = not show_mask
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```
