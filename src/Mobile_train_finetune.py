import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

from dataset import DeepFashionDataset
from model import get_mobilenet_finetune


# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =========================
# Create checkpoint folder
# =========================
os.makedirs("../models", exist_ok=True)


# =========================
# Dataset
# =========================
JSON_PATH = "/home/shantanu/Desktop/SEM 6/VR/Mini Project/master_train_annotations.json"

CLASSES = [
    "short sleeve top",
    "trousers",
    "shorts",
    "long sleeve top",
    "skirt"
]

dataset = DeepFashionDataset(
    JSON_PATH,
    CLASSES
)

train_loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

print("Dataset size:", len(dataset))


# =========================
# Model
# =========================
model = get_mobilenet_finetune()
model = model.to(device)


# =========================
# Class weights
# =========================
pos_weight = torch.tensor(
    [1.0425, 1.6228, 2.9682, 3.0327, 3.7077]
).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)


# =========================
# Optimizer
# =========================
optimizer = optim.Adam(model.parameters(), lr=1e-4)


# =========================
# Training
# =========================
EPOCHS = 5

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0.0

    progress_bar = tqdm(train_loader)

    for images, labels in progress_bar:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        progress_bar.set_description(
            f"Epoch {epoch+1}/{EPOCHS} Loss: {loss.item():.4f}"
        )

    epoch_loss = running_loss / len(train_loader)

    print(f"\nEpoch {epoch+1} Average Loss: {epoch_loss:.4f}")


    # =========================
    # Save checkpoint every epoch
    # =========================
    checkpoint_path = f"../models/mobilenet_finetune_epoch_{epoch+1}.pth"

    torch.save({
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": epoch_loss
    }, checkpoint_path)

    print(f"Checkpoint saved: {checkpoint_path}")


print("\nTraining complete.")