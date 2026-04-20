import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data.dataset import CuneiformDataset
from src.data.transforms import get_transforms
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
    transform=get_transforms(),
    label_to_idx=label_to_idx
)

val_dataset = CuneiformDataset(
    csv_file="data/interim/val_grouped.csv",
    transform=get_transforms(),
    label_to_idx=label_to_idx
)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

num_classes = len(label_to_idx)

model = get_resnet18(num_classes).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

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

EPOCHS = 10

for epoch in range(EPOCHS):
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

    print(f"Epoch {epoch+1}: Loss={total_loss:.4f}, Val Acc={val_acc:.4f}")
    torch.save(model.state_dict(), f"models/resnet18_grouped_epoch{epoch+1}.pth")