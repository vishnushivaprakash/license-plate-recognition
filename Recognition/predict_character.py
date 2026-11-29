
import cv2
import numpy as np
import json
import tensorflow as tf
from pathlib import Path

BASE_PATH = Path(r"V:\License Plate Recognition")

MODEL_PATH = BASE_PATH / "Models" / "character_cnn.keras"
MAPPING_PATH = BASE_PATH / "Recognition" / "class_mapping.json"

model = tf.keras.models.load_model(MODEL_PATH)

with open(MAPPING_PATH, "r") as file:
    class_mapping = json.load(file)

DATASET_PATH = BASE_PATH / "Dataset" / "archive" / "CNN letter Dataset"

image_path = next(
    (DATASET_PATH / "A").glob("*.jpg"),
    None
)

if image_path is None:
    image_path = next(
        (DATASET_PATH / "A").glob("*.png"),
        None
    )

if image_path is None:
    raise FileNotFoundError("No sample image found in class A")

image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

image = cv2.resize(image, (32, 40))
image = image.astype("float32") / 255.0
image = image.reshape(1, 40, 32, 1)

prediction = model.predict(image, verbose=0)

predicted_index = int(np.argmax(prediction))
predicted_character = class_mapping[str(predicted_index)]

confidence = float(np.max(prediction)) * 100

print("PREDICTION RESULT")
print("----------------------")
print("Actual character: A")
print("Predicted character:", predicted_character)
print("Confidence:", round(confidence, 2), "%")
