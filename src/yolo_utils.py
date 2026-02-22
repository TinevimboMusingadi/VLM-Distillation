"""YOLO coordinate conversion utilities."""

from collections.abc import Sequence


def convert_to_yolo(box_2d: Sequence[float]) -> tuple[float, float, float, float]:
    """Converts Gemini [ymin, xmin, ymax, xmax] (0-1000 scale) to YOLO format.

    YOLO format: [x_center, y_center, width, height] (0-1 normalized scale).

    Args:
        box_2d: Bounding box as [ymin, xmin, ymax, xmax] in 0-1000 scale.

    Returns:
        Tuple of (x_center, y_center, width, height) normalized to 0-1.
    """
    ymin, xmin, ymax, xmax = box_2d

    n_ymin = ymin / 1000.0
    n_xmin = xmin / 1000.0
    n_ymax = ymax / 1000.0
    n_xmax = xmax / 1000.0

    box_w = n_xmax - n_xmin
    box_h = n_ymax - n_ymin

    x_center = n_xmin + (box_w / 2)
    y_center = n_ymin + (box_h / 2)

    return x_center, y_center, box_w, box_h


def write_yolo_label(
    path: str,
    detections: list[dict],
    target_classes: list[str],
) -> None:
    """Writes YOLO format label file.

    Args:
        path: Output file path.
        detections: List of dicts with 'box_2d' and 'label' keys.
        target_classes: Ordered list of class names for class_id mapping.
    """
    with open(path, "w") as f:
        for d in detections:
            label_text = d["label"]
            if label_text in target_classes:
                class_id = target_classes.index(label_text)
                xc, yc, bw, bh = convert_to_yolo(d["box_2d"])
                f.write(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
