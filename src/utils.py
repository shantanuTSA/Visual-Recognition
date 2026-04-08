import torch

# ==========================================
# Classes (ORDER MUST MATCH PREPROCESSING)
# ==========================================
CLASSES = [
    "short sleeve top",
    "trousers",
    "shorts",
    "long sleeve top",
    "skirt"
]

# ==========================================
# Class Weights for BCEWithLogitsLoss
# ==========================================
POS_WEIGHTS = torch.tensor([
    1.0425,
    1.6228,
    2.9682,
    3.0327,
    3.7077
])