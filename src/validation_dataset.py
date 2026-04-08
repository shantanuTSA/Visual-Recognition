import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_DIR = "/home/shantanu/Desktop/SEM 6/VR/Mini Project/data/validation/image"
ANNO_DIR = "/home/shantanu/Desktop/SEM 6/VR/Mini Project/data/validation/annos"

CLASSES = [
    "short sleeve top",
    "trousers",
    "shorts",
    "long sleeve top",
    "skirt"
]


class DeepFashionValidationDataset(Dataset):

    def __init__(self):

        self.image_files = sorted(os.listdir(IMAGE_DIR))

        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor()
        ])


    def __len__(self):
        return len(self.image_files)


    def __getitem__(self, idx):

        img_name = self.image_files[idx]

        img_path = os.path.join(IMAGE_DIR, img_name)
        anno_path = os.path.join(ANNO_DIR, img_name.replace(".jpg",".json"))

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        label = torch.zeros(len(CLASSES))

        with open(anno_path) as f:
            data = json.load(f)

        for key in data:
            if key.startswith("item"):

                cat = data[key]["category_name"]

                if cat in CLASSES:
                    label[CLASSES.index(cat)] = 1

        return image, label