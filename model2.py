# =========================
# IMPORT LIBRARY
# =========================

import os
import cv2
import numpy as np

from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import joblib

# =========================
# LOAD DATA
# =========================
X = []
y = []

dataset_path = "dataset"
for label in os.listdir(dataset_path):
    class_folder = os.path.join(dataset_path, label)

    if not os.path.isdir(class_folder):
        continue

    for file in os.listdir(class_folder):
        img_path = os.path.join(class_folder, file)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img = cv2.resize(img, (128, 128))

        features = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            channel_axis=None
        )

        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

# =========================
# LABEL ENCODING
# =========================
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# =========================
# TRAIN TEST SPLIT (FIXED)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# =========================
# MODEL SVM
# =========================
model = SVC(
    kernel="linear",
    probability=True,
    decision_function_shape="ovr"
)

model.fit(X_train, y_train)

# =========================
# SAVE MODEL
# =========================
joblib.dump(model, "svm_multiclass.pkl")
joblib.dump(encoder, "label_encoder.pkl")

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_
)

print("\n=== EVALUATION RESULT ===")
print(f"Accuracy : {accuracy*100:.2f}%")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(report)
