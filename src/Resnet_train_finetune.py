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
# 1. CONFIG
# =========================
TOP_5_CLASSES = ["short sleeve top", "shorts", "trousers", "skirt", "long sleeve top"]

JSON_PATH = "/home/shantanu/Desktop/SEM 6/VR/Mini Project/master_train_annotations.json"
BATCH_SIZE = 16
EPOCHS = 5
SAVE_DIR = "../models"

# ✅ FIXED DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("🚀 Device:", device)
if device.type == "cuda":
    print("🔥 GPU:", torch.cuda.get_device_name(0))

os.makedirs(SAVE_DIR, exist_ok=True)

# =========================
# 2. DATA
# =========================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

print("📦 Loading dataset...")
full_dataset = DeepFashionDataset(JSON_PATH, TOP_5_CLASSES, transform=train_transform)

train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_data, val_data = random_split(full_dataset, [train_size, val_size])

# ✅ GPU-friendly DataLoader
train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True   # 🔥 important for GPU
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

# =========================
# 3. MODEL
# =========================
def get_resnet50_multilabel(num_classes):
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    for param in model.parameters():
        param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

model = get_resnet50_multilabel(len(TOP_5_CLASSES)).to(device)

# =========================
# 4. LOSS
# =========================
pos_weights = torch.tensor([1.0425, 1.6228, 2.9682, 3.0327, 3.7077]).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
optimizer = optim.Adam(model.fc.parameters(), lr=1e-4)

# =========================
# 5. TRAINING
# =========================
print(f"🏋️ Training on {device}...")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for images, labels in pbar:
        # ✅ move to GPU properly
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float()

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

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

    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    avg_loss = running_loss / len(train_loader)
    print(f"✅ Epoch {epoch+1} | Loss: {avg_loss:.4f} | F1: {f1:.4f}")

    # =========================
    # SAVE
    # =========================
    checkpoint_path = os.path.join(SAVE_DIR, f"resnet50_epoch_{epoch+1}.pth")

    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss,
        'f1': f1
    }, checkpoint_path)

    print(f"💾 Saved: {checkpoint_path}")

print("🎉 Training complete!")