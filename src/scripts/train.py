import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data.dataset import CuneiformDataset
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.resnet import get_resnet18

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
os.makedirs("models", exist_ok=True)

# Build label map from train only
train_probe = CuneiformDataset(
    csv_file="data/interim/train_grouped.csv",
    transform=None
)
label_to_idx = train_probe.label_to_idx

train_dataset = CuneiformDataset(
    csv_file="data/interim/train_grouped.csv",
    transform=get_train_transforms(),
    label_to_idx=label_to_idx
)

val_dataset = CuneiformDataset(
    csv_file="data/interim/val_grouped.csv",
    transform=get_val_transforms(),
    label_to_idx=label_to_idx
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

num_classes = len(label_to_idx)

model = get_resnet18(num_classes).to(DEVICE)

criterion = nn.CrossEntropyLoss()

# Phase 1: freeze backbone, only train the classifier head
for param in model.parameters():
    param.requires_grad = False
model.fc.requires_grad_(True)

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total

EPOCHS = 30
UNFREEZE_EPOCH = 5   # unfreeze full backbone after this epoch
best_acc = 0.0
phase = 1

print(f"Phase 1: training classifier head only (epochs 1-{UNFREEZE_EPOCH})")

for epoch in range(EPOCHS):

    # Phase 2: unfreeze everything with a lower lr
    if epoch == UNFREEZE_EPOCH and phase == 1:
        print(f"\nPhase 2: unfreezing full backbone with lr=1e-4")
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        # ReduceLROnPlateau: halves lr if val_acc stops improving for 3 epochs
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=3
            )
        phase = 2

    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    val_acc = evaluate(model, val_loader)
    current_lr = optimizer.param_groups[0]['lr']
    print(f"Epoch {epoch+1}: Loss={total_loss:.4f}, Val Acc={val_acc:.4f}, LR={current_lr:.2e}")

    # Step scheduler only in phase 2
    if phase == 2:
        scheduler.step(val_acc)

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "models/resnet18_best.pth")
        print(f"  → saved best model (val_acc={val_acc:.4f})")

print(f"\nDone. Best val accuracy: {best_acc:.4f}")