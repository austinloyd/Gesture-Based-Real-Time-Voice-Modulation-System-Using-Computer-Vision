"""
gesture_detector.py
Stable continuous gesture detection (no flicker, no shutdown)
"""

import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass
from collections import deque


# Gesture names
STOP      = "stop"
STANDBY   = "standby"
VOL_UP    = "volume_up"
VOL_DOWN  = "volume_down"
PREVIOUS  = "previous"
NEXT      = "next"
PICK_CALL = "pick_call"
NONE      = "none"


@dataclass
class GestureResult:
    gesture: str = NONE
    triggered: bool = True
    confidence: float = 0.0


class GestureDetector:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
        self.mp_draw = mp.solutions.drawing_utils

        self._palm_x_history = deque(maxlen=12)

        # 🔥 STICKY SYSTEM
        self._last_stable_gesture = NONE
        self._none_frames = 0
        self._NONE_HOLD_THRESHOLD = 5


    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0].landmark

            self.mp_draw.draw_landmarks(
                frame,
                results.multi_hand_landmarks[0],
                self.mp_hands.HAND_CONNECTIONS
            )

            result = self._classify(lm)
        else:
            self._palm_x_history.clear()
            result = self._handle_none()

        self._draw_label(frame, result)
        return result, frame


    def release(self):
        self.hands.close()


    def _classify(self, lm):

        def finger_up(tip, pip):
            return lm[tip].y < lm[pip].y - 0.02

        thumb_up_ext   = lm[4].y < lm[3].y - 0.02
        thumb_down_ext = lm[4].y > lm[3].y + 0.03

        index_up  = finger_up(8, 6)
        middle_up = finger_up(12, 10)
        ring_up   = finger_up(16, 14)
        pinky_up  = finger_up(20, 18)

        num_fingers_up = sum([index_up, middle_up, ring_up, pinky_up])

        self._palm_x_history.append(lm[0].x)

        # --- GESTURES ---

        if num_fingers_up == 4 and not thumb_up_ext:
            return self._emit(STOP, 0.95)

        if num_fingers_up == 0 and not thumb_up_ext and not thumb_down_ext:
            return self._emit(STANDBY, 0.95)

        if thumb_up_ext and num_fingers_up == 0:
            return self._emit(VOL_UP, 0.90)

        if thumb_down_ext and num_fingers_up == 0:
            return self._emit(VOL_DOWN, 0.90)

        if index_up and middle_up and not ring_up and not pinky_up:
            return self._emit(PICK_CALL, 0.90)

        swipe = self._detect_swipe()
        if swipe:
            return self._emit(swipe, 0.85)

        return self._handle_none()


    def _detect_swipe(self):
        if len(self._palm_x_history) < 10:
            return None

        xs = list(self._palm_x_history)
        delta = xs[-1] - xs[0]
        noise = np.std(xs)

        if abs(delta) > 0.18 and noise < 0.10:
            return NEXT if delta > 0 else PREVIOUS

        return None


    def _emit(self, gesture, confidence):
        self._last_stable_gesture = gesture
        self._none_frames = 0
        return GestureResult(gesture, True, confidence)


    def _handle_none(self):
        if self._last_stable_gesture != NONE:
            self._none_frames += 1

            if self._none_frames < self._NONE_HOLD_THRESHOLD:
                return GestureResult(self._last_stable_gesture, True, 0.5)

        self._last_stable_gesture = NONE
        self._none_frames = 0
        return GestureResult(NONE, True, 0.0)


    _LABELS = {
        STOP:      ("STOP", (0, 0, 220)),
        STANDBY:   ("STANDBY", (180, 180, 0)),
        VOL_UP:    ("VOL UP", (0, 220, 0)),
        VOL_DOWN:  ("VOL DOWN", (0, 140, 255)),
        PREVIOUS:  ("PREVIOUS", (255, 140, 0)),
        NEXT:      ("NEXT", (255, 80, 180)),
        PICK_CALL: ("PICK CALL", (0, 255, 100)),
        NONE:      ("...", (100, 100, 100)),
    }

    def _draw_label(self, frame, result):
        label, color = self._LABELS.get(result.gesture, ("?", (255, 255, 255)))
        h, w = frame.shape[:2]

        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
        cx = (w - tw) // 2

        cv2.putText(frame, label, (cx, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)