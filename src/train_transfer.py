import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

from dataset import DeepFashionDataset
from model import get_mobilenet_transfer


# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# dataset
dataset = DeepFashionDataset()

train_loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True,
    num_workers=4
)


# model
model = get_mobilenet_transfer()
model = model.to(device)


# loss
criterion = nn.BCEWithLogitsLoss()

# optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)


EPOCHS = 5


for epoch in range(EPOCHS):

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} Loss: {running_loss/len(train_loader)}")


# save model
torch.save(model.state_dict(), "../mobilenet_transfer.pth")

print("Model saved.")