
from pathlib import Path
from ultralytics import YOLO
import yaml

BASE_PATH = Path(r"V:\License Plate Recognition")

DATASET_PATH = (
    BASE_PATH / "Dataset" /
    "License Plate Recognition.v1-raw-images.yolov8"
)

DATA_YAML = DATASET_PATH / "data.yaml"

print("Checking YOLO dataset...")

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_YAML}")

with open(DATA_YAML, "r") as file:
    config = yaml.safe_load(file)

config["path"] = str(DATASET_PATH)
config["train"] = "train/images"
config["val"] = "valid/images"
config["test"] = "test/images"

TRAIN_YAML = BASE_PATH / "Detection" / "license_plate_data.yaml"

with open(TRAIN_YAML, "w") as file:
    yaml.safe_dump(config, file, sort_keys=False)

print("Dataset configuration verified.")

for split in ["train", "valid", "test"]:
    image_folder = DATASET_PATH / split / "images"
    label_folder = DATASET_PATH / split / "labels"

    images = list(image_folder.glob("*"))
    labels = list(label_folder.glob("*.txt"))

    print(f"{split}: {len(images)} images, {len(labels)} labels")

print("\nLoading YOLOv8n model...")

model = YOLO("yolov8n.pt")

print("\nStarting YOLO training...")

results = model.train(
    data=str(TRAIN_YAML),
    epochs=20,
    imgsz=640,
    batch=8,
    device="cpu",
    workers=2,
    patience=5,
    project=str(BASE_PATH / "runs" / "detect"),
    name="license_plate_fast",
    plots=True,
    save=True,
    cache=False
)

print("\nYOLO training completed!")
print("Best model:",
      BASE_PATH / "runs" / "detect" /
      "license_plate_fast" / "weights" / "best.pt")
