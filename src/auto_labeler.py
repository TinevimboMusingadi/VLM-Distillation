"""Auto-labeler: Gemini Teacher phase for object detection."""

import glob
import os
import time

from dotenv import load_dotenv

from src import gemini_client
from src import yolo_utils


def get_gemini_boxes(
    image_path: str,
    classes: list[str],
    api_key: str | None = None,
) -> tuple[list[dict], tuple[int, int]]:
    """Sends image to Gemini and returns bounding boxes plus image size.

    Args:
        image_path: Path to image file.
        classes: List of target class names.
        api_key: Optional API key; uses env GEMINI_API_KEY if not set.

    Returns:
        Tuple of (detections list, (width, height)). Detections are empty on error.
    """
    from PIL import Image

    load_dotenv()
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY not set. Pass api_key or set .env")
    gemini_client.configure(key)

    img = Image.open(image_path)
    detections = gemini_client.get_detections(img, classes)
    return detections, img.size


def main() -> None:
    """Batch process images: Gemini detects, write YOLO labels."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not set. Copy .env.example to .env and add your key."
        )

    target_classes_str = os.getenv("TARGET_CLASSES", "duck,goose")
    target_classes = [c.strip() for c in target_classes_str.split(",")]
    image_dir = os.getenv("IMAGE_DIR", "my_dataset/images")
    label_dir = os.getenv("LABEL_DIR", "my_dataset/labels")

    gemini_client.configure(api_key)

    os.makedirs(label_dir, exist_ok=True)
    image_files = glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(
        os.path.join(image_dir, "*.png")
    )

    print(f"Found {len(image_files)} images. Starting auto-labeling...")

    for img_file in image_files:
        filename = os.path.basename(img_file)
        file_root = os.path.splitext(filename)[0]

        print(f"Processing: {filename}...")

        detections = gemini_client.get_detections(img_file, target_classes)

        if not detections:
            print("  -> No objects found or error.")
            continue

        label_path = os.path.join(label_dir, f"{file_root}.txt")
        yolo_utils.write_yolo_label(label_path, detections, target_classes)

        print(f"  -> Saved {len(detections)} labels to {label_path}")

        time.sleep(1)


if __name__ == "__main__":
    main()
