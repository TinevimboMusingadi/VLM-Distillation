"""Convert YOLO labels to VLM training formats (PaliGemma, LLaVA/Qwen)."""

import json
from pathlib import Path


def _yolo_to_pixel_box(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    img_width: int,
    img_height: int,
) -> tuple[int, int, int, int]:
    """Converts YOLO normalized coords to pixel box (x1, y1, x2, y2).

    Args:
        x_center: Normalized center x (0-1).
        y_center: Normalized center y (0-1).
        width: Normalized box width (0-1).
        height: Normalized box height (0-1).
        img_width: Image width in pixels.
        img_height: Image height in pixels.

    Returns:
        Pixel box as (x1, y1, x2, y2).
    """
    x1 = int((x_center - width / 2) * img_width)
    y1 = int((y_center - height / 2) * img_height)
    x2 = int((x_center + width / 2) * img_width)
    y2 = int((y_center + height / 2) * img_height)
    return x1, y1, x2, y2


def _pixel_to_paligemma_loc(
    x1: int, y1: int, x2: int, y2: int,
    img_width: int, img_height: int,
) -> str:
    """Scales pixel box to 0-1024 and returns <locXXXX> tokens."""
    scale_x = 1024.0 / img_width
    scale_y = 1024.0 / img_height
    nx1 = max(0, min(1023, int(x1 * scale_x)))
    ny1 = max(0, min(1023, int(y1 * scale_y)))
    nx2 = max(0, min(1023, int(x2 * scale_x)))
    ny2 = max(0, min(1023, int(y2 * scale_y)))
    return f"<loc{nx1:04d}><loc{ny1:04d}><loc{nx2:04d}><loc{ny2:04d}>"


def yolo_to_paligemma(
    image_dir: str | Path,
    label_dir: str | Path,
    class_names: list[str],
    output_dir: str | Path,
    val_ratio: float = 0.1,
) -> tuple[str, str]:
    """Converts YOLO labels to PaliGemma JSONL training format.

    Each line: {"image": "f.jpg", "prefix": "detect c1; c2", "suffix": "..."}

    Args:
        image_dir: Directory containing images.
        label_dir: Directory containing YOLO .txt labels.
        class_names: Ordered list of class names.
        output_dir: Directory for train.jsonl and val.jsonl.
        val_ratio: Fraction of data for validation (default 0.1).

    Returns:
        Tuple of (train_path, val_path).
    """
    from PIL import Image

    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix_str = "detect " + "; ".join(class_names)
    examples: list[dict] = []

    for img_path in sorted(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png")):
        label_path = label_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        with Image.open(img_path) as img:
            w, h = img.size

        suffix_parts: list[str] = []
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id = int(parts[0])
                xc = float(parts[1])
                yc = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
                if class_id >= len(class_names):
                    continue
                x1, y1, x2, y2 = _yolo_to_pixel_box(xc, yc, bw, bh, w, h)
                loc_str = _pixel_to_paligemma_loc(x1, y1, x2, y2, w, h)
                suffix_parts.append(f"{loc_str} {class_names[class_id]}")

        if not suffix_parts:
            continue

        examples.append({
            "image": img_path.name,
            "prefix": prefix_str,
            "suffix": " ".join(suffix_parts),
        })

    # Split train/val
    n = len(examples)
    n_val = max(1, int(n * val_ratio)) if n > 0 else 0
    n_train = n - n_val
    train_examples = examples[:n_train]
    val_examples = examples[n_train:]

    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"

    with open(train_path, "w") as f:
        for ex in train_examples:
            f.write(json.dumps(ex) + "\n")
    with open(val_path, "w") as f:
        for ex in val_examples:
            f.write(json.dumps(ex) + "\n")

    return str(train_path), str(val_path)


def yolo_to_llava(
    image_dir: str | Path,
    label_dir: str | Path,
    class_names: list[str],
    output_dir: str | Path,
    val_ratio: float = 0.1,
) -> tuple[str, str]:
    """Converts YOLO labels to LLaVA/Qwen2-VL JSON training format.

    Format: [{"id": "...", "image": "f.jpg", "conversations": [...]}]

    Args:
        image_dir: Directory containing images.
        label_dir: Directory containing YOLO .txt labels.
        class_names: Ordered list of class names.
        output_dir: Directory for train.json and val.json.
        val_ratio: Fraction of data for validation (default 0.1).

    Returns:
        Tuple of (train_path, val_path).
    """
    from PIL import Image

    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    examples: list[dict] = []

    for img_path in sorted(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png")):
        label_path = label_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        with Image.open(img_path) as img:
            w, h = img.size

        parts_list: list[tuple[int, float, float, float, float]] = []
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id = int(parts[0])
                xc = float(parts[1])
                yc = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
                parts_list.append((class_id, xc, yc, bw, bh))

        if not parts_list:
            continue

        box_strs: list[str] = []
        for class_id, xc, yc, bw, bh in parts_list:
            if class_id >= len(class_names):
                continue
            x1, y1, x2, y2 = _yolo_to_pixel_box(xc, yc, bw, bh, w, h)
            box_strs.append(
                f"<ref>{class_names[class_id]}</ref><box>({x1},{y1}),({x2},{y2})</box>"
            )

        if not box_strs:
            continue

        prompt = "Detect the " + " and ".join(class_names) + " in this image."
        value = " ".join(box_strs)

        examples.append({
            "id": img_path.stem,
            "image": img_path.name,
            "conversations": [
                {"from": "human", "value": f"<image>\n{prompt}"},
                {"from": "gpt", "value": value},
            ],
        })

    n = len(examples)
    n_val = max(1, int(n * val_ratio)) if n > 0 else 0
    n_train = n - n_val
    train_examples = examples[:n_train]
    val_examples = examples[n_train:]

    train_path = output_dir / "train.json"
    val_path = output_dir / "val.json"

    with open(train_path, "w") as f:
        json.dump(train_examples, f, indent=2)
    with open(val_path, "w") as f:
        json.dump(val_examples, f, indent=2)

    return str(train_path), str(val_path)
