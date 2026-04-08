import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
import torchvision.models as models
from tqdm import tqdm
import os
import numpy as np
from sklearn.metrics import f1_score

from dataset import DeepFashionDataset

# =========================
# CONFIG
# =========================
JSON_PATH = "/home/shantanu/Desktop/SEM 6/VR/Mini Project/master_train_annotations.json"

CLASSES = [
    "short sleeve top",
    "trousers",
    "shorts",
    "long sleeve top",
    "skirt"
]

BATCH_SIZE = 16
EPOCHS = 10
SAVE_DIR = "../models"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🚀 Using device:", device)

os.makedirs(SAVE_DIR, exist_ok=True)

# =========================
# TRANSFORMS
# =========================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

# =========================
# DATASET
# =========================
print("📦 Loading dataset...")
dataset = DeepFashionDataset(JSON_PATH, CLASSES, transform=transform)

# 🔥 Optional: reduce for testing (REMOVE LATER)
# dataset.image_paths = dataset.image_paths[:10000]

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_data, val_data = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print(f"✅ Train size: {len(train_data)}, Val size: {len(val_data)}")

# =========================
# MODEL (FROM SCRATCH)
# =========================
print("🧠 Loading ResNet50 (from scratch)...")

model = models.resnet50(weights=None)   # 🔥 NO pretrained weights
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

model = model.to(device)

# =========================
# LOSS + OPTIMIZER
# =========================
pos_weights = torch.tensor([
    1.0425,
    1.6228,
    2.9682,
    3.0327,
    3.7077
]).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================
# TRAINING LOOP
# =========================
print("🏋️ Training started (SCRATCH)...")

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for images, labels in pbar:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float()

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

    avg_loss = running_loss / len(train_loader)

    # =========================
    # VALIDATION
    # =========================
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in val_loader:

            images = images.to(device, non_blocking=True)

            preds = torch.sigmoid(model(images))

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.numpy())

    y_true = np.vstack(all_labels)
    y_pred = (np.vstack(all_preds) > 0.5).astype(int)

    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print(f"✅ Epoch {epoch+1} | Loss: {avg_loss:.4f} | F1: {f1:.4f}")

    # =========================
    # SAVE CHECKPOINT
    # =========================
    save_path = os.path.join(SAVE_DIR, f"resnet50_scratch_epoch_{epoch+1}.pth")

    torch.save({
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": avg_loss,
        "f1": f1
    }, save_path)

    print(f"💾 Saved: {save_path}")

print("🎉 Training complete!")