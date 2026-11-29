from pathlib import Path
import cv2
from ultralytics import YOLO

BASE = Path(r"V:\License Plate Recognition")

MODEL_PATH = BASE / "runs" / "detect" / "license_plate" / "weights" / "best.pt"

IMAGE_PATH = (
    BASE / "Dataset" /
    "License Plate Recognition.v1-raw-images.yolov8" /
    "test" / "images" /
    "0002a5b67e5f0909_jpg.rf.c8f81ef986e3e99af6f349c200080453.jpg"
)

OUTPUT_DIR = BASE / "Results" / "plate_crops"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading YOLO model...")
model = YOLO(str(MODEL_PATH))

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

results = model.predict(
    source=image,
    imgsz=640,
    conf=0.25,
    verbose=False
)

count = 0
height, width = image.shape[:2]

for result in results:
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        pad_x = int((x2 - x1) * 0.05)
        pad_y = int((y2 - y1) * 0.05)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width, x2 + pad_x)
        y2 = min(height, y2 + pad_y)

        plate_crop = image[y1:y2, x1:x2]

        if plate_crop.size == 0:
            continue

        count += 1
        output_path = OUTPUT_DIR / f"plate_{count}.jpg"

        cv2.imwrite(str(output_path), plate_crop)

        print(f"Saved: {output_path}")
        print(f"Confidence: {float(box.conf[0]) * 100:.2f}%")

print("\nTotal cropped plates:", count)
print("Output folder:", OUTPUT_DIR)
