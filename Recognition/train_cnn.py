
import numpy as np
import tensorflow as tf
import json
import matplotlib.pyplot as plt
from pathlib import Path
from tensorflow.keras import layers, models, callbacks

BASE_PATH = Path(r"V:\License Plate Recognition")
DATA_PATH = BASE_PATH / "Recognition" / "prepared_dataset.npz"
MAPPING_PATH = BASE_PATH / "Recognition" / "class_mapping.json"
MODEL_PATH = BASE_PATH / "Models" / "character_cnn.keras"
RESULT_PATH = BASE_PATH / "Results"

RESULT_PATH.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

print("Loading prepared dataset...")

data = np.load(DATA_PATH)

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

with open(MAPPING_PATH, "r") as file:
    class_mapping = json.load(file)

num_classes = len(class_mapping)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Classes:", num_classes)

print("\nBuilding CNN model...")

model = models.Sequential([
    layers.Input(shape=(40, 32, 1)),

    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

print("\nStarting CNN training...")

history = model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

print("\nEvaluating CNN model...")

test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=1
)

print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))

model.save(MODEL_PATH)

plt.figure(figsize=(10, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("CNN Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig(RESULT_PATH / "cnn_accuracy.png")
plt.show()

plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("CNN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig(RESULT_PATH / "cnn_loss.png")
plt.show()

print("\nCNN TRAINING COMPLETED!")
print("Model saved at:", MODEL_PATH)
