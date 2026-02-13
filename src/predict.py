import os
import numpy as np
import librosa
from tensorflow.keras.models import load_model

# Safe project root detection
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "phishing_detector.h5")

MAX_LEN = 128

# Load trained model
model = load_model(MODEL_PATH)


def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=22050)

    mel = librosa.feature.melspectrogram(y=audio, sr=sr)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] < MAX_LEN:
        pad_width = MAX_LEN - mel_db.shape[1]
        mel_db = np.pad(mel_db, pad_width=((0, 0), (0, pad_width)))
    else:
        mel_db = mel_db[:, :MAX_LEN]

    return mel_db


def predict_audio(file_path):
    features = extract_features(file_path)
    features = features[np.newaxis, ..., np.newaxis]

    prediction = model.predict(features)[0][0]

    print(f"\nConfidence Score: {prediction:.4f}")

    if prediction > 0.5:
        print("🚨 Phishing Call Detected")
    else:
        print("✅ Non-Phishing Call")


if __name__ == "__main__":
    file_path = input("Enter path of audio file: ")
    predict_audio(file_path)
