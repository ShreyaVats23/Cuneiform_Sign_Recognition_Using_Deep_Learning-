# Cuneiform Sign Recognition with Sequential Context Reranking

A deep learning pipeline for automatic recognition of cuneiform signs from tablet images, combining a ResNet-18 visual classifier with bigram/trigram language models to rerank predictions using sequential context.

---

## Project Overview

Cuneiform is one of the earliest writing systems in human history. This project addresses the challenge of automatically identifying individual cuneiform signs from cropped tablet images. The pipeline has two stages:

1. **Visual Classification** — A fine-tuned ResNet-18 produces a ranked list of top-5 candidate signs for each image
2. **Sequential Reranking** — A bigram/trigram language model uses the positional context of signs within a tablet to rerank those candidates

---

## Results

Top-1:    0.5794
Top-3:    0.7732  
Top-5:    0.8422
Reranked: 0.5832 (+0.0038)
Recovery: 2.16%

The model correctly identifies the sign on first guess in **57.8%** of cases across ~200 sign classes. The correct answer appears in the top 5 candidates **84.3%** of the time.

---

## Project Structure

```
cuneiform/
├── data/
│   ├── raw/images/          # Downloaded tablet images (CDLI)
│   ├── processed/crops/     # Individual cropped sign images
│   └── interim/
│       ├── train_grouped.csv
│       ├── val_grouped.csv
│       ├── bigram_probs.json
│       └── trigram_probs.json
├── models/
│   └── resnet18_best.pth    # Best saved checkpoint
├── src/
│   ├── data/
│   │   ├── dataset.py           # PyTorch Dataset class
│   │   ├── transforms.py        # Train/val image transforms
│   │   ├── prepare_splits.py    # Crop signs from tablet images
│   │   ├── filter_dataset.py    # Remove rare classes (<20 samples)
│   │   ├── split_grouped.py     # Group-aware train/val split
│   │   └── download_cdli_images.py
│   ├── models/
│   │   └── resnet.py            # ResNet-18/50 definitions
│   ├── evaluation/
│   │   ├── predict_topk.py      # Top-K accuracy evaluation
│   │   └── confusion.py         # Confusion matrix analysis
│   ├── context/
│   │   ├── build_ngrams.py      # Build bigram language model
│   │   ├── build_trigrams.py    # Build trigram language model
│   │   ├── beam_search.py       # Beam search with n-gram reranking
│   │   ├── rerank.py            # Simple greedy reranker
│   │   └── rerank_eval.py       # Full evaluation pipeline
│   └── scripts/
│       ├── train.py             # Main training script
│       └── finetune.py          # Fine-tuning from checkpoint
└── README.md
```

---

## Setup

```bash
# Clone and enter project
cd /Users/shreyavats/Desktop/Cuneiform/cuneiform

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running the Project (End to End)

### Step 1 — Prepare the data
```bash
# Crop individual signs from tablet images
python3 src/data/prepare_splits.py

# Remove classes with fewer than 20 samples
python3 src/data/filter_dataset.py

# Group-aware train/val split (no tablet leaks across sets)
python3 src/data/split_grouped.py
```

### Step 2 — Train the model
```bash
python3 -m src.scripts.train
```
Trains ResNet-18 with ImageNet pretrained weights. Uses gradual unfreezing:
- Epochs 1–5: classifier head only (lr=1e-3)
- Epochs 6–30: full backbone (lr=1e-4, ReduceLROnPlateau)

### Step 3 — Evaluate vision model
```bash
python3 -m src.evaluation.predict_topk
```
Prints Top-1, Top-3, Top-5 accuracy.

### Step 4 — Build language models
```bash
python3 -m src.context.build_ngrams
python3 -m src.context.build_trigrams
```

### Step 5 — Run full evaluation with reranking
```bash
python3 -m src.context.rerank_eval
```
Prints baseline accuracy, reranked accuracy, recovery rate, and top confused sign pairs.

---

## Key Design Decisions

**Group-aware splitting** (`split_grouped.py`)
Signs from the same tablet segment are kept together in either train or val — never split across both. This prevents data leakage and gives honest accuracy numbers.

**Spatial sorting for reading order** (`build_ngrams.py`)
Signs within each group are sorted by `y_center` then `x_center` before building n-grams, preserving the natural top-to-bottom, left-to-right reading order of cuneiform tablets.

**Pretrained ImageNet weights** (`resnet.py`)
Despite the domain gap (natural images vs ancient script), ImageNet-pretrained edge and texture features transfer well to cuneiform sign recognition.

**Log-space beam search** (`beam_search.py`)
Scores are accumulated in log space to avoid floating point underflow over long sequences. Uses trigram → bigram → uniform fallback chain.

**Validation transforms** (`transforms.py`)
Random flips and rotations are applied only during training, not evaluation. The validation transform is deterministic (resize + normalize only).

---

## Model Architecture

- **Base model:** ResNet-18 pretrained on ImageNet
- **Classifier head:** replaced final `fc` layer with `Linear(512, num_classes)`
- **Input size:** 224 × 224 RGB
- **Normalisation:** ImageNet mean/std `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`
- **Training:** Adam optimizer, CrossEntropyLoss, batch size 32

---

## Language Model

**Bigram:** `P(sign_i | sign_{i-1})` — probability of current sign given previous sign within the same tablet segment.

**Trigram:** `P(sign_i | sign_{i-2}, sign_{i-1})` — extends context to two previous signs. Falls back to bigram if the pair was not seen in training.

**Beam search** (width=3) maintains the top-3 most probable sequences at each step, combining visual probability and language model score:

```
score = 3 × log(visual_prob) + 0.1 × log(language_prob)
```

The high visual weight reflects that the language model is sparse (599 unique contexts), making the vision model more reliable than sequential context for this dataset size.

---

## Limitations & Future Work

- The bigram/trigram model is sparse — more tablet data would significantly improve reranking
- Trigram contexts seen in training: **599** — insufficient for strong sequential signal
- Top confused sign pairs (e.g. True=15 → Pred=80, 20 times) suggest visually similar signs that could benefit from attention-based fine-grained features
- Future: ResNet-50, attention mechanisms, or a transformer-based sequence model could close the Top-1 vs Top-5 gap further

---

## Dataset

Images sourced from the [CDLI (Cuneiform Digital Library Initiative)](https://cdli.earth). Bounding box annotations from the cuneiform sign detection dataset.