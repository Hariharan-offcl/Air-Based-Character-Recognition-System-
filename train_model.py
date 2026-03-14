"""
Train / Fine-tune the character recognition model.

This script can:
1. Train from scratch using MNIST (digits only, fallback if no CNN)
2. Fine-tune the pre-trained EMNIST CNN with custom air-written samples

Usage:
    python train_model.py              # Auto-detects available model
    python train_model.py --finetune   # Force fine-tuning the CNN
"""

import os
import sys
import struct
import cv2
import numpy as np


# ─── Custom Dataset Loader ──────────────────────────────────────────────────────

def load_custom_dataset(dataset_path):
    """
    Load custom air-written character images from dataset/ folder.

    Expected structure:
        dataset/
        ├── 0/  (images of digit 0)
        ├── A/  (images of letter A)
        ├── b/  (images of letter b)
        ...
    """
    X = []
    y = []
    label_names = []

    for label in sorted(os.listdir(dataset_path)):
        label_path = os.path.join(dataset_path, label)

        if not os.path.isdir(label_path):
            continue

        for img_name in os.listdir(label_path):
            if not img_name.endswith(('.png', '.jpg', '.jpeg')):
                continue

            img_path = os.path.join(label_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            img = cv2.resize(img, (28, 28))
            X.append(img)
            y.append(label)

            if label not in label_names:
                label_names.append(label)

    return np.array(X) if X else None, y if y else None, label_names


# ─── MNIST Loader (fallback) ────────────────────────────────────────────────────

def load_mnist_images(filepath):
    """Load MNIST images from raw idx3-ubyte binary file."""
    with open(filepath, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num_images, rows, cols)
    return images


def load_mnist_labels(filepath):
    """Load MNIST labels from raw idx1-ubyte binary file."""
    with open(filepath, 'rb') as f:
        magic, num_labels = struct.unpack('>II', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels


# ─── Fine-tune CNN ──────────────────────────────────────────────────────────────

def finetune_cnn(custom_X, custom_y, label_map):
    """Fine-tune the pre-trained CNN with custom air-written samples."""
    import tensorflow as tf
    import json

    model_path = os.path.join("models", "emnist_cnn_model.keras")
    model = tf.keras.models.load_model(model_path)

    # Create reverse label map: character → class index
    reverse_map = {v: int(k) for k, v in label_map.items()}

    # Filter samples that match existing labels
    X_filtered = []
    y_filtered = []
    for img, label_char in zip(custom_X, custom_y):
        if label_char in reverse_map:
            X_filtered.append(img)
            y_filtered.append(reverse_map[label_char])

    if not X_filtered:
        print("  No matching labels found in custom dataset!")
        return

    X = np.array(X_filtered).astype('float32') / 255.0
    X = X.reshape(-1, 28, 28, 1)
    y = tf.keras.utils.to_categorical(np.array(y_filtered), len(label_map))

    print(f"  Fine-tuning on {len(X)} custom samples...")

    # Freeze conv layers, train only dense layers
    for layer in model.layers:
        if 'conv' in layer.name or 'batch' in layer.name:
            layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.fit(X, y, epochs=5, batch_size=16, verbose=1)

    # Save fine-tuned model
    model.save(model_path)
    print(f"\n  Fine-tuned model saved to {model_path}")


# ─── Train KNN from scratch (fallback) ─────────────────────────────────────────

def train_knn():
    """Train a KNN classifier on MNIST data (digits only, fallback)."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import accuracy_score
    import joblib

    mnist_dir = os.path.join("data", "mnist")
    model_path = os.path.join("models", "model.pkl")

    print("Loading MNIST training data...")
    train_images = load_mnist_images(os.path.join(mnist_dir, "train-images.idx3-ubyte"))
    train_labels = load_mnist_labels(os.path.join(mnist_dir, "train-labels.idx1-ubyte"))

    X_mnist = train_images.reshape(len(train_images), -1).astype(np.float64)
    y_mnist = train_labels.astype(int)
    print(f"  MNIST samples loaded: {len(X_mnist)}")

    # Load custom dataset
    X_custom, y_custom, _ = load_custom_dataset("dataset")

    if X_custom is not None and len(X_custom) > 0:
        # Filter to digits only
        X_dig = []
        y_dig = []
        for img, label in zip(X_custom, y_custom):
            if label.isdigit():
                X_dig.append(img.flatten())
                y_dig.append(int(label))

        if X_dig:
            X_dig = np.array(X_dig).astype(np.float64)
            print(f"  Custom digit samples loaded: {len(X_dig)}")
            X_train = np.vstack([X_mnist, X_dig])
            y_train = np.concatenate([y_mnist, y_dig])
        else:
            X_train, y_train = X_mnist, y_mnist
    else:
        print("  No custom samples found. Training on MNIST only.")
        X_train, y_train = X_mnist, y_mnist

    print(f"\nTraining KNN classifier (k=3)...")
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    # Test accuracy
    print("\nEvaluating on MNIST test set...")
    test_images = load_mnist_images(os.path.join(mnist_dir, "t10k-images.idx3-ubyte"))
    test_labels = load_mnist_labels(os.path.join(mnist_dir, "t10k-labels.idx1-ubyte"))
    X_test = test_images.reshape(len(test_images), -1).astype(np.float64)
    y_test = test_labels.astype(int)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"  Test Accuracy: {acc * 100:.2f}%")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")
    print("Training complete!")


# ─── Main ───────────────────────────────────────────────────────────────────────

def main():
    import json

    cnn_model_path = os.path.join("models", "emnist_cnn_model.keras")
    label_map_path = os.path.join("models", "label_map.json")

    has_cnn = os.path.exists(cnn_model_path) and os.path.exists(label_map_path)

    if has_cnn:
        print("=" * 50)
        print("EMNIST CNN Model Detected")
        print("=" * 50)

        with open(label_map_path, 'r') as f:
            label_map = json.load(f)

        # Check for custom samples to fine-tune
        X_custom, y_custom, labels = load_custom_dataset("dataset")

        if X_custom is not None and len(X_custom) > 0:
            print(f"\nFound {len(X_custom)} custom samples for labels: {labels}")
            print("Fine-tuning CNN with custom air-written samples...\n")
            finetune_cnn(X_custom, y_custom, label_map)
        else:
            print("\nNo custom samples found in dataset/.")
            print("Use air_write_capture.py to collect samples, then re-run this script.")
            print("The CNN model is already ready for use with main.py!")
    else:
        print("=" * 50)
        print("No CNN model found — Training KNN (digits only)")
        print("=" * 50)
        print("\nTo get full A-Z + 0-9 recognition:")
        print("  1. Open train_emnist_colab.ipynb in Google Colab")
        print("  2. Train the CNN (5 min on GPU)")
        print("  3. Download model files to models/\n")
        train_knn()


if __name__ == "__main__":
    main()