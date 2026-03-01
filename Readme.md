# VLM-Distillation: Distilling Gemini's Sight into Qwen

**Teach small 2B models to see like giants.**

This repository contains a pipeline to "clone" the object detection capabilities of large proprietary models (Gemini 2.5 Pro) into efficient, local models (Qwen2.5-VL-3B) for custom datasets.

## Features

- **Auto-Labeler:** Python script to query Gemini for bounding boxes (0-1000 norm) and convert to YOLO/JSON.
- **Data Formatter:** Converts YOLO labels to PaliGemma JSONL or LLaVA JSON for training.
- **Training Notebooks:** PaliGemma (TPU/GPU) and Qwen2.5-VL (GPU) LoRA fine-tuning on Colab.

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

### Training (Student Phase)

After running the auto-labeler, train a Student model on the labeled data:

**PaliGemma (TPU or GPU):**

1. Open `notebooks/train_paligemma_colab.ipynb`.
2. In Colab: Runtime > Change runtime type > TPU or GPU.
3. Add `KAGGLE_USERNAME` and `KAGGLE_KEY` to Colab Secrets.
4. Run all cells. Data is converted to PaliGemma JSONL; use with [big_vision](https://github.com/google-research/big_vision) or [Roboflow PaliGemma notebook](https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/how-to-finetune-paligemma-on-detection-dataset.ipynb).

**Qwen2.5-VL (GPU):**

1. Open `notebooks/train_qwen_vl_colab.ipynb`.
2. In Colab: Runtime > Change runtime type > GPU (T4 or A100).
3. Run all cells. LoRA fine-tunes Qwen2.5-VL-3B on your detection data.

**Training dependencies:**

```bash
pip install -r requirements-train.txt
```

## Configuration

Copy `.env.example` to `.env` and set:

- `GEMINI_API_KEY` — Your Gemini API key.
- `TARGET_CLASSES` — Comma-separated class names (default: `duck,goose`).
- `IMAGE_DIR` — Path to images (default: `my_dataset/images`).
- `LABEL_DIR` — Path for output labels (default: `my_dataset/labels`).
