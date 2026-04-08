import torch.nn as nn

# =========================
# MobileNet Imports
# =========================
from torchvision.models import mobilenet_v3_large
from torchvision.models import MobileNet_V3_Large_Weights


# =========================
# ResNet50 Imports
# =========================
from torchvision.models import resnet50
from torchvision.models import ResNet50_Weights


# =====================================================
#               MOBILE NET MODELS
# =====================================================

# -------------------------
# Transfer Learning
# -------------------------
def get_mobilenet_transfer(num_classes=5):

    model = mobilenet_v3_large(
        weights=MobileNet_V3_Large_Weights.DEFAULT
    )

    # Freeze backbone
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace classifier
    model.classifier[3] = nn.Linear(1280, num_classes)

    return model


# -------------------------
# Fine-Tuning
# -------------------------
def get_mobilenet_finetune(num_classes=5):

    model = mobilenet_v3_large(
        weights=MobileNet_V3_Large_Weights.DEFAULT
    )

    # Train entire network
    model.classifier[3] = nn.Linear(1280, num_classes)

    return model


# -------------------------
# Training From Scratch
# -------------------------
def get_mobilenet_scratch(num_classes=5):

    model = mobilenet_v3_large(weights=None)

    model.classifier[3] = nn.Linear(1280, num_classes)

    return model


# =====================================================
#               RESNET50 MODELS
# =====================================================

# -------------------------
# Transfer Learning
# -------------------------
def get_resnet50_transfer(num_classes=5):

    model = resnet50(weights=ResNet50_Weights.DEFAULT)

    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace final fully connected layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model


# -------------------------
# Fine-Tuning
# -------------------------
def get_resnet50_finetune(num_classes=5):

    model = resnet50(weights=ResNet50_Weights.DEFAULT)

    # Train entire network
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model


# -------------------------
# Training From Scratch
# -------------------------
def get_resnet50_scratch(num_classes=5):

    model = resnet50(weights=None)

    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model