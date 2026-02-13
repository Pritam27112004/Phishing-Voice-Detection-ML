from sklearn.model_selection import train_test_split
from dataloader import load_dataset
from model import build_model
import os

X, y = load_dataset()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = build_model(X_train.shape[1:])

history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=16,
    validation_data=(X_test, y_test)
)

loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

os.makedirs("models", exist_ok=True)
model.save("models/phishing_detector.h5")

from sklearn.metrics import classification_report
import numpy as np

y_pred = model.predict(X_test)
y_pred_classes = (y_pred > 0.5).astype(int)

print(classification_report(y_test, y_pred_classes))
