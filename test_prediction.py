from pathlib import Path

import cv2

from src.predict import MaskPredictor

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"

predictor = MaskPredictor()

for class_name in ["with_mask", "without_mask"]:
    folder = DATASET_DIR / class_name

    images = [
        path for path in folder.rglob("*")
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    if not images:
        print(f"No images found in {class_name}")
        continue

    image_path = images[0]
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path}")
        continue

    result = predictor.predict(image)

    print(f"\nActual class: {class_name}")
    print(f"Predicted: {result['label']}")
    print(f"Confidence: {result['confidence']}%")
    print(f"Image: {image_path.name}")