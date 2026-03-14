"""
Preprocessing utilities for Air-Based Character Recognition.
Converts raw finger trajectory canvas drawings into 28x28 grayscale images
that match the EMNIST format for accurate CNN predictions.
"""

import cv2
import numpy as np
from scipy import ndimage


def trajectory_to_image(canvas):
    """
    Convert a raw canvas (BGR, 480x640) with a drawn character
    into a clean 28x28 grayscale image matching EMNIST format.

    Steps:
        1. Convert to grayscale
        2. Thicken thin strokes via dilation
        3. Find bounding box and crop
        4. Center using center of mass (EMNIST-style)
        5. Resize to 20x20 and place in 28x28 with 4px border
        6. Apply Gaussian blur for anti-aliasing

    Args:
        canvas: numpy array (480, 640, 3) BGR image with white drawing on black

    Returns:
        numpy array (28, 28) grayscale image, values 0-255
    """

    # Convert to grayscale
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    # Find bounding box of the drawn content
    coords = cv2.findNonZero(gray)

    if coords is None:
        return np.zeros((28, 28), dtype=np.uint8)

    # Thicken strokes slightly (air-writing produces thin lines)
    kernel = np.ones((3, 3), np.uint8)
    gray = cv2.dilate(gray, kernel, iterations=1)

    # Crop to bounding box
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(gray))
    digit = gray[y:y+h, x:x+w]

    # Make it square
    size = max(w, h)
    square = np.zeros((size, size), dtype=np.uint8)
    y_off = (size - h) // 2
    x_off = (size - w) // 2
    square[y_off:y_off+h, x_off:x_off+w] = digit

    # Resize to 20x20 (EMNIST places characters in 20x20 within 28x28)
    resized = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)

    # Place in 28x28 canvas with 4px border (matching EMNIST centering)
    result = np.zeros((28, 28), dtype=np.uint8)

    # Center using center of mass for EMNIST-accurate positioning
    cy, cx = ndimage.center_of_mass(resized)

    # Calculate offset to center the mass at (14, 14) in the 28x28 image
    shift_x = int(round(14 - cx)) - 4  # -4 because we place at offset 4
    shift_y = int(round(14 - cy)) - 4

    # Clamp offsets
    shift_x = max(0, min(shift_x, 8))
    shift_y = max(0, min(shift_y, 8))

    result[shift_y:shift_y+20, shift_x:shift_x+20] = resized

    # Apply slight Gaussian blur (matches EMNIST anti-aliasing)
    result = cv2.GaussianBlur(result, (3, 3), 0.5)

    return result
