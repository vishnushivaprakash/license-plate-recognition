
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random

DATASET_PATH = Path(
    r"V:\License Plate Recognition\Dataset\archive\CNN letter Dataset"
)

IMAGE_SIZE = (32, 40)

images = []
labels = []
class_names = []
class_counts = {}

print("Starting dataset loading...")

for class_folder in sorted(DATASET_PATH.iterdir()):

    if not class_folder.is_dir():
        continue

    class_name = class_folder.name
    class_names.append(class_name)

    count = 0

    for image_path in class_folder.iterdir():

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = cv2.resize(image, IMAGE_SIZE)

        images.append(image)
        labels.append(class_name)
        count += 1

    class_counts[class_name] = count

X = np.array(images, dtype=np.uint8)
y = np.array(labels)

print("\nDATASET SUMMARY")
print("--------------------------")
print("Total classes:", len(class_names))
print("Total images:", len(X))
print("Image shape:", X.shape)
print("Label shape:", y.shape)

print("\nCLASS-WISE IMAGE COUNT")
for name, count in class_counts.items():
    print(name, ":", count)

print("\nDisplaying sample images...")

random.seed(42)
sample_indices = random.sample(
    range(len(X)), min(12, len(X))
)

plt.figure(figsize=(12, 7))

for i, index in enumerate(sample_indices):
    plt.subplot(3, 4, i + 1)
    plt.imshow(X[index], cmap="gray")
    plt.title("Character: " + y[index])
    plt.axis("off")

plt.tight_layout()
plt.show()

print("\nDataset loading completed successfully!")
