"""
Predict a character from a canvas image using the trained CNN model.

Supports full character recognition (A-Z, a-z, 0-9) via EMNIST ByMerge.
Falls back to the old KNN model if CNN is not available.
"""

import os
import json
import cv2
import numpy as np
from utils.preprocess import trajectory_to_image

# ─── Model Loading ──────────────────────────────────────────────────────────────

MODEL_DIR = "models"
CNN_MODEL_PATH = os.path.join(MODEL_DIR, "emnist_cnn_model.keras")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "label_map.json")
KNN_MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")

CONFIDENCE_THRESHOLD = 40  # Minimum confidence % to show prediction

model = None
label_map = None
model_type = None  # 'cnn' or 'knn'

# Try loading CNN model first (EMNIST full character recognition)
if os.path.exists(CNN_MODEL_PATH) and os.path.exists(LABEL_MAP_PATH):
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(CNN_MODEL_PATH)
        with open(LABEL_MAP_PATH, 'r') as f:
            label_map = json.load(f)
        model_type = 'cnn'
        print(f"[INFO] CNN model loaded — {len(label_map)} classes (A-Z + 0-9)")
    except Exception as e:
        print(f"[WARNING] Failed to load CNN model: {e}")

# Fall back to KNN model (digits only)
if model is None and os.path.exists(KNN_MODEL_PATH):
    try:
        import joblib
        model = joblib.load(KNN_MODEL_PATH)
        model_type = 'knn'
        print(f"[INFO] KNN model loaded (digits 0-9 only)")
    except Exception as e:
        print(f"[WARNING] Failed to load KNN model: {e}")

if model is None:
    print(f"[WARNING] No model found. Run train_model.py or upload CNN model to models/")


# ─── Prediction ─────────────────────────────────────────────────────────────────

def predict(canvas):
    """
    Predict the character drawn on the canvas.

    Args:
        canvas: numpy array (480, 640, 3) BGR image with white drawing on black

    Returns:
        tuple: (predicted_character: str, confidence: float, top3: list)
               confidence is 0-100%, or -1 if using KNN
               top3 is list of (char, confidence%) for debugging
    """

    if model is None:
        return "?", 0.0, []

    # Convert canvas to 28x28 using the preprocessing pipeline
    img_28 = trajectory_to_image(canvas)

    if model_type == 'cnn':
        # CNN expects (1, 28, 28, 1) normalized to [0, 1]
        data = img_28.astype('float32') / 255.0
        data = data.reshape(1, 28, 28, 1)

        # Get prediction probabilities
        pred_probs = model.predict(data, verbose=0)[0]
        pred_class = int(np.argmax(pred_probs))
        confidence = float(pred_probs[pred_class]) * 100

        # Map class index to character
        character = label_map.get(str(pred_class), "?")

        # Top-3 predictions for debugging
        top3_idx = np.argsort(pred_probs)[-3:][::-1]
        top3 = [(label_map.get(str(i), "?"), float(pred_probs[i]) * 100) for i in top3_idx]

        # Apply confidence threshold
        if confidence < CONFIDENCE_THRESHOLD:
            return "?", confidence, top3

        return character, confidence, top3

    else:
        # KNN: flatten to 784 features
        data = img_28.flatten().reshape(1, -1).astype(np.float64)
        prediction = model.predict(data)
        return str(prediction[0]), -1.0, []