# VLM-Distillation: Distilling Gemini's Sight into Qwen

**Teach small 2B models to see like giants.**

This repository contains a pipeline to "clone" the object detection capabilities of large proprietary models (Gemini 1.5 Pro) into efficient, local models (Qwen2.5-VL-3B) for custom datasets.

## Features

- **Auto-Labeler:** Python script to query Gemini for bounding boxes (0-1000 norm) and convert to YOLO/JSON.
- **Data Formatter:** Automatically cleans and preps data for VLM fine-tuning.
- **Training Recipe:** LoRA fine-tuning config for Qwen2.5-VL (planned).

## Workflow

1. **Teacher Phase:** Gemini detects objects in your raw images.
2. **Translation Phase:** Scripts convert Gemini's text output to standard detection formats.
3. **Student Phase:** Qwen-VL is fine-tuned to predict those exact coordinates.

## Prerequisites

- Python 3.10+
- Gemini API key from [aistudio.google.com](https://aistudio.google.com)

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

Place images in `my_dataset/images/` (`.jpg` or `.png`).

## Usage

### CLI

```bash
python -m src.auto_labeler
```

### Notebook (Cursor + Colab)

1. Open `notebooks/test_auto_labeler.ipynb` in Cursor.
2. Click **Select Kernel** (top right) > **Colab** > **New Colab Server**.
3. Sign in when prompted.
4. Set your API key: add `%env GEMINI_API_KEY=your_key` in a cell, or use Colab Secrets.
5. Run all cells.

Execution runs on Colab's cloud (free GPU/TPU available).

## Configuration

Copy `.env.example` to `.env` and set:

- `GEMINI_API_KEY` — Your Gemini API key.
- `TARGET_CLASSES` — Comma-separated class names (default: `duck,goose`).
- `IMAGE_DIR` — Path to images (default: `my_dataset/images`).
- `LABEL_DIR` — Path for output labels (default: `my_dataset/labels`).
