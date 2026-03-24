"""
Gesture reference:
  Full palm open   → STOP
  Closed fist      → STANDBY
  Thumbs up        → VOLUME UP   (repeats while held)
  Thumbs down      → VOLUME DOWN (repeats while held)
  Swipe right      → PREVIOUS
  Swipe left       → NEXT
  V-sign (2 finger)→ PICK CALL
"""

import cv2
from gesture_detector import GestureDetector

CAMERA_INDEX = 1

detector = GestureDetector()
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera error")
    exit(1)

last_gesture = ""

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    result, frame = detector.process_frame(frame)

    # Clean print (no spam)
    if result.gesture == "none":
        last_gesture = ""

    elif result.gesture != last_gesture:
        print(f"> {result.gesture.upper().replace('_',' ')} ({result.confidence:.0%})")
        last_gesture = result.gesture

    cv2.imshow("Gesture Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
detector.release()
cv2.destroyAllWindows()