import cv2
from pathlib import Path

BASE = Path(r"V:\License Plate Recognition")

INPUT_DIR = BASE / "Results" / "plate_crops"
OUTPUT_DIR = BASE / "Results" / "preprocessed_plates"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for image_path in sorted(INPUT_DIR.glob("*.jpg")):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path.name)
        continue

    height, width = image.shape[:2]

    scale = max(4, 400 // width)

    resized = cv2.resize(
        image,
        (width * scale, height * scale),
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    denoised = cv2.bilateralFilter(gray, 9, 75, 75)

    enhanced = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    ).apply(denoised)

    output_path = OUTPUT_DIR / image_path.name

    cv2.imwrite(str(output_path), enhanced)

    print("Processed:", image_path.name)
    print("Original:", width, "x", height)
    print("Enhanced:", enhanced.shape[1], "x", enhanced.shape[0])
    print("Saved:", output_path)

print("\nPlate preprocessing completed!")
