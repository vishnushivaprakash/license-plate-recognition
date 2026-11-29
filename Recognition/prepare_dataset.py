
import cv2
import numpy as np
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATASET_PATH = Path(
    r"V:\License Plate Recognition\Dataset\archive\CNN letter Dataset"
)

OUTPUT_PATH = Path(
    r"V:\License Plate Recognition\Recognition"
)

images = []
labels = []

print("Loading dataset...")

for folder in sorted(DATASET_PATH.iterdir()):
    if not folder.is_dir():
        continue

    for file in folder.iterdir():
        if file.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
            continue

        img = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = cv2.resize(img, (32, 40))

        images.append(img)
        labels.append(folder.name)

X = np.array(images, dtype=np.uint8)
y = np.array(labels)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

X = X.astype("float32") / 255.0
X = X.reshape(-1, 40, 32, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

np.savez_compressed(
    OUTPUT_PATH / "prepared_dataset.npz",
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test
)

with open(OUTPUT_PATH / "class_mapping.json", "w") as f:
    json.dump(
        {int(i): str(label) for i, label in enumerate(encoder.classes_)},
        f,
        indent=4
    )

print("\nDATASET PREPARATION COMPLETED")
print("Total images:", len(X))
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Number of classes:", len(encoder.classes_))
print("Image dimensions:", X.shape[1:])
print("Saved prepared_dataset.npz")
print("Saved class_mapping.json")
