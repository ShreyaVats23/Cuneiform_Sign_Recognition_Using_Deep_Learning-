"""
train.py — trains ResNet-18 on either ColorA or SketchB condition.

Usage:
    python3 -m src.scripts.train --condition colora
    python3 -m src.scripts.train --condition sketchb
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data.dataset import CuneiformDataset
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.resnet import get_resnet18

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
os.makedirs("models", exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--condition", choices=["colora", "sketchb"], default="colora",
    help="Which imaging condition to train on: colora or sketchb"
)
args = parser.parse_args()

TRAIN_CSV  = f"data/interim/train_{args.condition}.csv"
VAL_CSV    = f"data/interim/val_{args.condition}.csv"
MODEL_PATH = f"models/resnet18_best_{args.condition}.pth"

print(f"\nTraining on condition: {args.condition.upper()}")
print(f"Train CSV:  {TRAIN_CSV}")
print(f"Val CSV:    {VAL_CSV}")
print(f"Model out:  {MODEL_PATH}\n")

# Build label map from train only
train_probe  = CuneiformDataset(csv_file=TRAIN_CSV, transform=None)
label_to_idx = train_probe.label_to_idx

train_dataset = CuneiformDataset(
    csv_file=TRAIN_CSV, transform=get_train_transforms(), label_to_idx=label_to_idx
)
val_dataset = CuneiformDataset(
    csv_file=VAL_CSV, transform=get_val_transforms(), label_to_idx=label_to_idx
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False, num_workers=0)

num_classes = len(label_to_idx)
model       = get_resnet18(num_classes).to(DEVICE)
criterion   = nn.CrossEntropyLoss()


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            preds   = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return correct / total


# Phase 1: train classifier head only
for param in model.parameters():
    param.requires_grad = False
model.fc.requires_grad_(True)

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

EPOCHS         = 30
UNFREEZE_EPOCH = 5
best_acc       = 0.0
phase          = 1

print(f"Phase 1: classifier head only (epochs 1–{UNFREEZE_EPOCH})")

for epoch in range(EPOCHS):

    if epoch == UNFREEZE_EPOCH and phase == 1:
        print(f"\nPhase 2: full backbone unfrozen (lr=1e-4)")
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3
        )
        phase = 2

    model.train()
    total_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        loss = criterion(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    val_acc    = evaluate(model, val_loader)
    current_lr = optimizer.param_groups[0]["lr"]
    print(f"Epoch {epoch+1:02d}: loss={total_loss:.4f}  val_acc={val_acc:.4f}  lr={current_lr:.2e}")

    if phase == 2:
        scheduler.step(val_acc)

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"  → saved best ({val_acc:.4f})")

print(f"\nDone. Best val accuracy [{args.condition.upper()}]: {best_acc:.4f}")