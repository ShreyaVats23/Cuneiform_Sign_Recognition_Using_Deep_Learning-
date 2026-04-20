# 🏺 Cuneiform Sign Recognition + Context-Aware Reranking

## 📌 Overview

This project builds an end-to-end pipeline for **cuneiform sign classification** using deep learning, followed by a **context-aware reranking system**.

The system has two main components:

1. **Visual Model (ResNet18/50)**
   Classifies cropped cuneiform signs into discrete sign classes.

2. **Context Engine (N-gram based)**
   Uses sequential dependencies between signs to refine predictions.

---

## 🧠 Key Idea

Instead of relying only on a classifier:

```
Image → Class
```

We extend it to:

```
Image → Top-K Predictions → Context → Final Prediction
```

---

## 📂 Project Structure

```
cuneiform_project/
│
├── data/
│   ├── raw/
│   │   └── images/                 # Downloaded CDLI images
│   │
│   ├── processed/
│   │   └── crops/                  # Cropped sign images
│   │
│   └── interim/
│       ├── train.csv               # Filtered dataset
│       ├── val.csv
│       └── bigram_probs.json       # Context model
│
├── models/
│   └── resnet18_epoch*.pth         # Saved model weights
│
├── src/
│   ├── data/
│   │   ├── download_cdli_images.py
│   │   ├── prepare_splits.py
│   │   ├── filter_dataset.py
│   │   ├── split.py
│   │   ├── split_grouped.py
│   │   └── dataset.py
│   │
│   ├── models/
│   │   └── resnet.py
│   │
│   ├── scripts/
│   │   └── train.py
│   │
│   ├── evaluation/
│   │   └── predict_topk.py
│   │
│   ├── context/
│   │   ├── build_ngrams.py
│   │   └── rerank_eval.py
│
├── README.md
└── requirements.txt
```

---

## ⚙️ Script Descriptions

### 🔹 `download_cdli_images.py`

* Downloads tablet images from CDLI
* Saves them into:

  ```
  data/raw/images/
  ```

---

### 🔹 `prepare_splits.py`

* Reads:

  * annotations CSV
  * bounding boxes
* Crops individual signs from tablet images
* Outputs:

  ```
  data/processed/crops/
  data/interim/train.csv
  ```

Each row contains:

* image_path
* label
* tablet id
* segment id

---

### 🔹 `filter_dataset.py`

* Removes rare classes
* Keeps only sufficiently represented labels
* Reduces noise

Example output:

```
Original samples: 3163
Filtered samples: 2257
Remaining classes: 42
```

---

### 🔹 `split.py`

* Simple train/val split

---

### 🔹 `split_grouped.py` ⭐ (IMPORTANT)

* Splits data by **group_id (tablet + segment)**
* Prevents leakage between train and validation

Output:

```
Train: 1165
Val: 1092
Overlap groups: 0
```

---

### 🔹 `dataset.py`

Defines:

```python
class CuneiformDataset
```

Responsibilities:

* Load images
* Apply transforms
* Convert labels → indices

---

### 🔹 `resnet.py`

Defines model builders:

```python
get_resnet18(num_classes)
get_resnet50(num_classes)
```

* Loads ImageNet pretrained weights
* Replaces final FC layer

---

### 🔹 `train.py`

* Main training script
* Handles:

  * model initialization
  * training loop
  * validation loop
  * checkpoint saving

Outputs:

```
models/resnet18_epochX.pth
```

---

### 🔹 `predict_topk.py`

* Runs inference on validation set
* Computes:

  * Top-1 accuracy
  * Top-3 accuracy
  * Top-5 accuracy

---

### 🔹 `build_ngrams.py`

* Builds bigram probabilities:

  ```
  P(next_label | previous_label)
  ```
* Saves:

  ```
  data/interim/bigram_probs.json
  ```

---

### 🔹 `rerank_eval.py`

* Applies context-based reranking
* Compares:

  ```
  baseline accuracy vs reranked accuracy
  ```

---

## 🚀 Full Execution Pipeline

Follow this **exact order**:

---

### 1️⃣ Download images

```bash
python src/data/download_cdli_images.py
```

---

### 2️⃣ Generate cropped dataset

```bash
python src/data/prepare_splits.py
```

---

### 3️⃣ Filter dataset

```bash
python src/data/filter_dataset.py
```

---

### 4️⃣ Split dataset (group-aware)

```bash
python src/data/split_grouped.py
```

---

### 5️⃣ Train model

```bash
python -m src.scripts.train
```

Expected output:

```
Epoch X: Loss=..., Val Acc=...
```

---

### 6️⃣ Evaluate model (Top-K)

```bash
python -m src.evaluation.predict_topk
```

Example:

```
Top-1 Accuracy: ~0.26
Top-5 Accuracy: ~0.56
```

---

### 7️⃣ Build context model

```bash
python src/context/build_ngrams.py
```

---

### 8️⃣ Run context reranking

```bash
python -m src.context.rerank_eval
```

---

## 📊 Current Results (Example)

| Metric   | Value   |
| -------- | ------- |
| Top-1    | ~26%    |
| Top-5    | ~56%    |
| Reranked | ~25–26% |

---

## ⚠️ Current Challenges

* Context model not improving accuracy significantly
* Sequence ordering is noisy
* Dataset is relatively small
* Bigram model is too weak

---

## 🔧 Next Improvements

### Model

* Train ResNet50
* Add data augmentation

### Context

* Fix sequence ordering (y → x sorting)
* Use trigram instead of bigram
* Implement beam search

### Advanced

* Sequence models (LSTM / Transformer)
* Joint vision + language model

---

## 🧪 Key Insight

Your system works best when:

```
Top-K is strong → Context selects correct candidate
```

Right now:

* Model is decent
* Context needs stronger structure

---

## 📦 Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🧹 .gitignore

Create `.gitignore`:

```
# Python
__pycache__/
*.pyc

# Virtual env
.env/

# Data
data/raw/images/
data/processed/
data/interim/

# Models
models/*.pth

# Mac
.DS_Store
```

---

## 🎯 Summary

This project implements:

* End-to-end ML pipeline
* CNN-based sign recognition
* Context-aware reranking system

It is a strong foundation for:

* sequence modeling
* structured prediction
* multimodal research

---
