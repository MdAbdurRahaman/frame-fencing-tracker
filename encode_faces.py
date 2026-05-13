import os
import pickle
from pathlib import Path

import cv2
import face_recognition

KNOWN_FACES_DIR = Path("known_faces")
DATA_DIR = Path("data")
ENCODINGS_PATH = DATA_DIR / "known_encodings.pkl"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def get_person_name(filename: str) -> str:
    stem = Path(filename).stem
    name = stem.split("_")[0]
    return name.strip().title()


def main():
    DATA_DIR.mkdir(exist_ok=True)
    known_encodings = []
    known_names = []

    if not KNOWN_FACES_DIR.exists():
        print("known_faces folder not found. Creating it now.")
        KNOWN_FACES_DIR.mkdir(exist_ok=True)
        return

    image_paths = [
        p for p in KNOWN_FACES_DIR.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not image_paths:
        print("No images found in known_faces/.")
        print("Add images like rahim_1.jpg, karim_1.jpg, then run again.")
        return

    for image_path in image_paths:
        print(f"Processing: {image_path.name}")
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"  Skipped: could not read image {image_path}")
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(image_rgb, model="hog")
        encodings = face_recognition.face_encodings(image_rgb, boxes)

        if len(encodings) == 0:
            print("  Skipped: no face found")
            continue

        if len(encodings) > 1:
            print("  Warning: multiple faces found. Using the first face only.")

        known_encodings.append(encodings[0])
        known_names.append(get_person_name(image_path.name))
        print(f"  Added as: {known_names[-1]}")

    if not known_encodings:
        print("No usable face encodings created.")
        return

    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump({"encodings": known_encodings, "names": known_names}, f)

    print(f"\nSaved {len(known_encodings)} face encodings to {ENCODINGS_PATH}")


if __name__ == "__main__":
    main()
