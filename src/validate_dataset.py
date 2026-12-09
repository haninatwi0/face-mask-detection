
from pathlib import Path
from PIL import Image

DATASET_DIR = Path("dataset")

classes = ["with_mask", "without_mask"]
valid_extensions = {".jpg", ".jpeg", ".png"}

total_valid = 0
total_invalid = 0

for class_name in classes:
    folder = DATASET_DIR / class_name

    valid = 0
    invalid = 0

    for image_path in folder.rglob("*"):
        if image_path.suffix.lower() not in valid_extensions:
            continue

        try:
            with Image.open(image_path) as image:
                image.verify()
            valid += 1

        except Exception:
            invalid += 1
            print("Invalid image:", image_path)

    total_valid += valid
    total_invalid += invalid

    print(f"\n{class_name}")
    print("Valid images:", valid)
    print("Invalid images:", invalid)

print("\n========== SUMMARY ==========")
print("Total valid:", total_valid)
print("Total invalid:", total_invalid)
print("Validation completed.")
