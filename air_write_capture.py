"""
Air Writing Capture Script.

Captures air-written character samples using webcam and hand tracking.
Saves each sample as a 28x28 grayscale PNG in dataset/<label>/ folder.

Supports both digits (0-9) and letters (a-z, A-Z) for EMNIST training.

Controls:
    - Pinch (index + thumb) to draw
    - Release pinch to stop drawing
    - Press 's' to save the current drawing
    - Press 'c' to clear the canvas
    - Press ESC to quit
"""

import os
import cv2
import numpy as np
import math
from hand_tracking import get_index_finger
from utils.preprocess import trajectory_to_image


def get_next_filename(folder):
    """Get the next available filename like img_001.png, img_002.png, etc."""
    os.makedirs(folder, exist_ok=True)
    existing = [f for f in os.listdir(folder) if f.endswith('.png')]
    return f"img_{len(existing) + 1:03d}.png"


def run_capture():
    """Main capture loop for collecting air-written character samples."""

    # Ask user which character they want to capture
    label = input("Enter the character to capture (0-9, a-z, or A-Z): ").strip()

    if len(label) != 1 or not label.isalnum():
        print("Invalid input! Please enter a single letter or digit.")
        return

    save_folder = os.path.join("dataset", label)
    os.makedirs(save_folder, exist_ok=True)

    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    last_point = None
    is_drawing = False
    sample_count = len([f for f in os.listdir(save_folder) if f.endswith('.png')])

    cap = cv2.VideoCapture(0)

    print(f"\nCapturing character '{label}' — Samples saved so far: {sample_count}")
    print("Controls: Pinch=Draw | [s] Save | [c] Clear | [ESC] Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame, finger, thumb = get_index_finger(frame)

        if finger and thumb:
            distance = math.hypot(finger[0] - thumb[0], finger[1] - thumb[1])

            if distance < 40:  # Pinch = draw
                is_drawing = True
                cv2.circle(frame, finger, 10, (0, 0, 255), -1)

                if last_point is not None:
                    cv2.line(canvas, last_point, finger, (255, 255, 255), 5)
                last_point = finger
            else:
                is_drawing = False
                cv2.circle(frame, finger, 10, (0, 255, 0), -1)
                last_point = None
        else:
            last_point = None
            is_drawing = False

        combined = cv2.add(frame, canvas)

        # Display info on screen
        state = "DRAWING" if is_drawing else "HOVER"
        state_color = (0, 0, 255) if is_drawing else (0, 255, 0)
        cv2.putText(combined, f"Char: '{label}'  |  Saved: {sample_count}  |  Pen: {state}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 2)
        cv2.putText(combined, "Pinch=Draw | [s] Save | [c] Clear | [ESC] Quit",
                    (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Air Writing Capture", combined)

        key = cv2.waitKey(1)

        if key == ord('c'):
            canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            last_point = None

        if key == ord('s'):
            # Convert trajectory to 28x28 MNIST-format image
            img_28 = trajectory_to_image(canvas)

            # Save the image
            filename = get_next_filename(save_folder)
            filepath = os.path.join(save_folder, filename)
            cv2.imwrite(filepath, img_28)

            sample_count += 1
            print(f"  Saved: {filepath}  (Total: {sample_count})")

            # Clear canvas for next sample
            canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            last_point = None

        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone! Total samples for character '{label}': {sample_count}")


if __name__ == "__main__":
    run_capture()