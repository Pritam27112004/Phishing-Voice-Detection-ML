import os
import numpy as np
import librosa

# Get project root directory safely
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
MAX_LEN = 128


def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=22050)

    mel = librosa.feature.melspectrogram(y=audio, sr=sr)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Padding or trimming
    if mel_db.shape[1] < MAX_LEN:
        pad_width = MAX_LEN - mel_db.shape[1]
        mel_db = np.pad(mel_db, pad_width=((0, 0), (0, pad_width)))
    else:
        mel_db = mel_db[:, :MAX_LEN]

    return mel_db


def load_dataset():
    X = []
    y = []

    for label, folder in enumerate(["NonPhishing", "Phishing"]):

        folder_path = os.path.join(DATASET_PATH, folder)

        for file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file)
            features = extract_features(file_path)
            X.append(features)
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    X = X[..., np.newaxis]

    return X, y
