
import torch
from torch import nn
from transformers import CLIPModel, CLIPProcessor


# ========================================
# Model Configuration
# ========================================

MODEL_ID = "openai/clip-vit-base-patch32"

CLASSES = [
    "battery",
    "biological",
    "brown-glass",
    "cardboard",
    "clothes",
    "green-glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
    "white-glass"
]


# ========================================
# CLIP Classification Model
# ========================================

class Model(nn.Module):

    def __init__(self, paired=False):
        super().__init__()

        self.paired = paired

        # Load pretrained CLIP model
        self.clip = CLIPModel.from_pretrained(MODEL_ID)

        # Freeze pretrained encoder parameters
        self.clip.requires_grad_(False)

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(1024 if paired else 512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, len(CLASSES))
        )

    # ----------------------------------------
    # Feature Extraction
    # ----------------------------------------

    @torch.no_grad()
    def features(self, pixels, ids=None, mask=None):
        self.clip.eval()

        # Extract image embeddings
        image = self.clip.visual_projection(
            self.clip.vision_model(
                pixel_values=pixels
            ).pooler_output
        )

        # Normalize image embeddings
        image = nn.functional.normalize(
            image,
            dim=-1
        )

        # Return image-only features when text is unavailable
        if ids is None:
            return image, None

        # Extract text embeddings
        text = self.clip.text_projection(
            self.clip.text_model(
                input_ids=ids,
                attention_mask=mask
            ).pooler_output
        )

        # Normalize text embeddings
        text = nn.functional.normalize(
            text,
            dim=-1
        )

        return image, text

    # ----------------------------------------
    # Forward Pass
    # ----------------------------------------

    def forward(self, image, text=None):

        # Combine image and text embeddings
        # when multimodal classification is enabled
        if self.paired:

            if text is None:
                text = torch.zeros_like(image)

            image = torch.cat(
                (image, text),
                dim=-1
            )

        # Generate classification logits
        return self.head(image)
