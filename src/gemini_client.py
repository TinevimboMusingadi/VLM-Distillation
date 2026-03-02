"""Gemini API client for object detection."""

import json
from pathlib import Path

import google.generativeai as genai
from PIL import Image


def configure(api_key: str) -> None:
    """Initializes the Gemini API client.

    Args:
        api_key: Gemini API key from aistudio.google.com.
    """
    genai.configure(api_key=api_key)


def get_detections(
    image: Image.Image | str | Path,
    classes: list[str],
    model_name: str = "gemini-3-flash",
) -> list[dict]:
    """Sends image to Gemini and returns bounding box detections.

    Args:
        image: PIL Image, or path to image file.
        classes: List of target class names to detect.
        model_name: Gemini model identifier.

    Returns:
        List of dicts with 'box_2d' and 'label' keys. Empty list on error.
    """
    if isinstance(image, (str, Path)):
        image = Image.open(image)

    prompt = f"""
Return a bounding box for each instance of the following classes: {', '.join(classes)}.

Return the result as a JSON list of objects. Each object must have:
- "box_2d": [ymin, xmin, ymax, xmax] (integers 0-1000)
- "label": "string" (must be one of the requested classes)

Example output:
[
    {{"box_2d": [100, 200, 500, 600], "label": "{classes[0]}"}}
]
"""

    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(
            [prompt.strip(), image],
            generation_config={"response_mime_type": "application/json"},
        )
        return json.loads(response.text)
    except Exception:
        return []
