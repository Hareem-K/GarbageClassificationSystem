
import re

from PIL import ImageOps

import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms


# ========================================
# Waste Classification Categories
# ========================================

CLASSES = [
    "Black",
    "Blue",
    "Green",
    "Other"
]


# ========================================
# Text Preprocessing
# ========================================

def tokens(s):
    """Convert text into lowercase alphanumeric tokens."""

    return re.findall(
        r"[a-z0-9]+",
        s.lower()
    )


def encode(s, vocab):
    """Encode text into a binary bag-of-words vector."""

    x = torch.zeros(len(vocab) + 1)

    for t in tokens(s):

        x[
            vocab.get(t, len(vocab))
        ] = 1

    return x


# ========================================
# Image Preprocessing
# ========================================

def transform(train=False):

    return transforms.Compose([

        transforms.Resize((224, 224)),

        *(
            [transforms.RandomHorizontalFlip()]
            if train
            else []
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])


# ========================================
# Multimodal ResNet18 Model
# ========================================

class Model(nn.Module):

    def __init__(self, n, pretrained=False):

        super().__init__()

        # Image feature extraction
        self.image = resnet18(
            weights=(
                ResNet18_Weights.DEFAULT
                if pretrained
                else None
            )
        )

        # Remove original classification layer
        self.image.fc = nn.Identity()

        # Freeze image encoder
        self.image.requires_grad_(False)

        # Text feature extraction
        self.text = nn.Sequential(
            nn.Linear(n, 64),
            nn.ReLU()
        )

        # Multimodal classification head
        self.head = nn.Sequential(
            nn.Linear(576, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 4)
        )

    # ----------------------------------------
    # Forward Pass
    # ----------------------------------------

    def forward(self, x, t):

        self.image.eval()

        with torch.no_grad():

            z = self.image(x)

        return self.head(
            torch.cat(
                [z, self.text(t)],
                1
            )
        )
