# Air-Based Character Recognition System

Recognize handwritten characters (A–Z + 0–9) drawn in the air using your webcam.

## How It Works

1. **Hand Tracking** — MediaPipe detects your index finger and thumb
2. **Pinch to Draw** — Pinch your thumb and index finger to draw; release to stop
3. **CNN Recognition** — A trained CNN predicts the character when you lift your pen
4. **Real-time Display** — See the prediction and confidence % live on screen

## Project Structure

```
├── data/mnist/                  # MNIST raw files (digit fallback)
├── dataset/                     # Custom air-written samples (A-Z, 0-9)
├── models/
│   ├── emnist_cnn_model.keras   # Trained CNN (from Colab)
│   ├── label_map.json           # Class index → character mapping
│   └── model.pkl                # KNN model (digit fallback)
├── utils/preprocess.py          # Canvas → 28×28 image conversion
├── hand_tracking.py             # MediaPipe hand landmark detection
├── air_write_capture.py         # Capture custom training samples
├── train_model.py               # Fine-tune CNN / train KNN
├── predict_character.py         # Character prediction (CNN or KNN)
├── main.py                      # Main application
├── train_emnist_colab.ipynb     # Google Colab training notebook
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the CNN Model (Google Colab)
1. Open `train_emnist_colab.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Set runtime to **GPU** (`Runtime → Change runtime type → T4 GPU`)
3. Run all cells (~5 minutes)
4. Download `emnist_cnn_model.keras` and `label_map.json`
5. Place both files in the `models/` folder

### 3. Run the Application
```bash
python main.py
```

## Controls

| Action | How |
|--------|-----|
| Draw | Pinch index finger + thumb together |
| Stop drawing | Release the pinch |
| Clear canvas | Press `c` |
| Quit | Press `ESC` |

## Collect Custom Samples

To improve accuracy for your writing style:
```bash
python air_write_capture.py    # Prompts for character label
python train_model.py          # Fine-tunes CNN with your samples
```

## Technologies

- **OpenCV** — webcam capture and image processing
- **MediaPipe** — hand landmark detection (Tasks API)
- **TensorFlow/Keras** — CNN model for character recognition
- **EMNIST ByMerge** — 814K handwritten character dataset (47 classes)
- **scikit-learn** — KNN fallback model
