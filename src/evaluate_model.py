import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

from validation_dataset import DeepFashionValidationDataset
from model import get_mobilenet_scratch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


dataset = DeepFashionValidationDataset()

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=False,
    num_workers=4
)

print("Validation dataset size:", len(dataset))


# Load model
model = get_mobilenet_scratch()

checkpoint = torch.load("Scratch_models/mobilenet_scratch_epoch_10.pth")

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)

model.eval()


all_preds = []
all_labels = []

with torch.no_grad():

    for images, labels in tqdm(loader):

        images = images.to(device)

        outputs = model(images)

        preds = torch.sigmoid(outputs)

        preds = (preds > 0.5).cpu()

        all_preds.append(preds)
        all_labels.append(labels)


all_preds = torch.cat(all_preds).numpy()
all_labels = torch.cat(all_labels).numpy()


precision = precision_score(all_labels, all_preds, average="macro")
recall = recall_score(all_labels, all_preds, average="macro")
f1 = f1_score(all_labels, all_preds, average="macro")


print("\nValidation Results")
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

from validation_dataset import DeepFashionValidationDataset
from model import get_mobilenet_scratch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


dataset = DeepFashionValidationDataset()

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=False,
    num_workers=4
)

print("Validation dataset size:", len(dataset))


# Load model
model = get_mobilenet_scratch()

checkpoint = torch.load("Scratch_models/mobilenet_scratch_epoch_10.pth")

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)

model.eval()


all_preds = []
all_labels = []

with torch.no_grad():

    for images, labels in tqdm(loader):

        images = images.to(device)

        outputs = model(images)

        preds = torch.sigmoid(outputs)

        preds = (preds > 0.5).cpu()

        all_preds.append(preds)
        all_labels.append(labels)


all_preds = torch.cat(all_preds).numpy()
all_labels = torch.cat(all_labels).numpy()


precision = precision_score(all_labels, all_preds, average="macro")
recall = recall_score(all_labels, all_preds, average="macro")
f1 = f1_score(all_labels, all_preds, average="macro")


print("\nValidation Results")
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
