"""
Air-Based Character Recognition System
Main Application

Tracks your index finger via webcam and recognizes characters drawn in the air.
Supports full A-Z + 0-9 recognition with the EMNIST CNN model.
Speaks the recognized character aloud using text-to-speech.

Controls:
    - Point index finger to see cursor
    - Pinch (index + thumb) to draw
    - Release pinch to stop drawing and trigger prediction + speech
    - Press 'c' to clear the canvas
    - Press ESC to quit
"""

import cv2
import numpy as np
import math
import threading
import queue
import atexit
from hand_tracking import get_index_finger
from predict_character import predict

# ─── Text-to-Speech Setup ───────────────────────────────────────────────────────
# Uses a single persistent worker thread + queue to avoid pyttsx3 cross-thread bugs

speech_queue = queue.Queue()
tts_ready = False


def _tts_worker():
    """Persistent TTS worker — reinitializes engine per call (Windows SAPI5 fix)."""
    import pyttsx3

    while True:
        char = speech_queue.get()
        if char is None:  # Poison pill to stop
            break
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            engine.setProperty('volume', 1.0)
            text = char.upper() if char.isalpha() else char
            engine.say(text)
            engine.runAndWait()
            engine.stop()
            del engine
        except Exception as e:
            print(f"[TTS Error] {e}")
        speech_queue.task_done()


try:
    import pyttsx3
    # Start the persistent TTS worker
    tts_thread = threading.Thread(target=_tts_worker, daemon=True)
    tts_thread.start()
    tts_ready = True
    print("[INFO] Text-to-Speech enabled")

    def cleanup_tts():
        speech_queue.put(None)  # Send poison pill to stop worker
    atexit.register(cleanup_tts)

except Exception as e:
    print(f"[INFO] Text-to-Speech not available (install pyttsx3): {e}")


def speak_character(character):
    """Queue a character to be spoken. Always speaks — no cooldown."""
    if not tts_ready:
        return
    speech_queue.put(character)


# ─── Main Application ───────────────────────────────────────────────────────────

canvas = np.zeros((480, 640, 3), dtype=np.uint8)
last_point = None
is_drawing = False
was_drawing = False
last_prediction = None
last_confidence = 0.0
last_top3 = []

cap = cv2.VideoCapture(0)

print("\nAir-Based Character Recognition System")
print("Controls: Pinch=Draw | Release=Predict+Speak | [c] Clear | [ESC] Quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame, finger, thumb = get_index_finger(frame)

    if finger and thumb:
        distance = math.hypot(finger[0] - thumb[0], finger[1] - thumb[1])

        if distance < 40:  # Pinch = PEN DOWN
            is_drawing = True

            # Draw the writing cursor: crosshair + dot
            cv2.circle(frame, finger, 12, (0, 0, 255), 2)        # outer ring
            cv2.circle(frame, finger, 3, (0, 0, 255), -1)        # center dot
            cv2.line(frame, (finger[0]-18, finger[1]), (finger[0]+18, finger[1]), (0, 0, 255), 1)  # horizontal
            cv2.line(frame, (finger[0], finger[1]-18), (finger[0], finger[1]+18), (0, 0, 255), 1)  # vertical

            if last_point is not None:
                cv2.line(canvas, last_point, finger, (255, 255, 255), 5)
            last_point = finger
        else:  # PEN UP — hovering
            # Show pointer cursor (arrow-like indicator)
            cv2.circle(frame, finger, 8, (0, 255, 0), 2)
            cv2.circle(frame, finger, 2, (0, 255, 0), -1)

            # Predict on transition: drawing → hovering
            if was_drawing and np.any(canvas):
                last_prediction, last_confidence, last_top3 = predict(canvas)
                # Speak every character prediction
                if last_prediction and last_prediction != "?":
                    speak_character(last_prediction)

            is_drawing = False
            last_point = None
    else:
        if was_drawing and np.any(canvas):
            last_prediction, last_confidence, last_top3 = predict(canvas)
            if last_prediction and last_prediction != "?":
                speak_character(last_prediction)
        last_point = None
        is_drawing = False

    was_drawing = is_drawing

    combined = cv2.add(frame, canvas)

    # ── Display prediction ──
    if last_prediction and last_prediction != "?":
        if last_confidence >= 0:
            pred_text = f"Prediction: {last_prediction} ({last_confidence:.0f}%)"
        else:
            pred_text = f"Prediction: {last_prediction}"
        cv2.putText(combined, pred_text, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    else:
        cv2.putText(combined, "Prediction: --", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 100, 100), 3)

    # ── Top-3 predictions ──
    if last_top3:
        top3_text = " | ".join([f"{ch}: {c:.0f}%" for ch, c in last_top3])
        cv2.putText(combined, f"Top 3: {top3_text}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)

    # ── Pen state indicator ──
    state = "DRAWING" if is_drawing else "HOVER"
    state_color = (0, 0, 255) if is_drawing else (0, 255, 0)
    cv2.putText(combined, f"Pen: {state}", (520, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)

    cv2.putText(combined, "Pinch=Draw | [c] Clear | [ESC] Quit",
                (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("Air Writing Recognition", combined)

    key = cv2.waitKey(1)

    if key == ord('c'):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        last_point = None
        last_prediction = None
        last_confidence = 0.0
        last_top3 = []

    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()