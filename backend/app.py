
from pathlib import Path
from io import BytesIO

import torch

from fastapi import (
    FastAPI,
    File,
    Form,
    UploadFile,
    HTTPException
)

from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

from model import (
    Model,
    CLASSES,
    MODEL_ID,
    CLIPProcessor
)


# ========================================
# FastAPI Configuration
# ========================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


# ========================================
# Load Trained CLIP Model
# ========================================

path = Path(__file__).with_name(
    "clip_weights.pt"
)

model = None
processor = None

if path.exists():

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    # Verify checkpoint compatibility
    if checkpoint["classes"] != CLASSES:
        raise ValueError(
            "Checkpoint class mismatch"
        )

    # Initialize model
    model = Model(
        checkpoint["paired"]
    )

    model.head.load_state_dict(
        checkpoint["head"]
    )

    model.eval()

    # Load CLIP processor
    processor = CLIPProcessor.from_pretrained(
        MODEL_ID
    )


# ========================================
# Health Check Endpoint
# ========================================

@app.get("/health")
def health():

    return {
        "ready": model is not None,
        "paired": model.paired if model else False
    }


# ========================================
# Waste Prediction Endpoint
# ========================================

@app.post("/predict")
async def predict(
    photo: UploadFile = File(...),
    title: str = Form(...)
):

    # ----------------------------------------
    # Validate Model Availability
    # ----------------------------------------

    if model is None:

        raise HTTPException(
            503,
            "Train the CLIP model first "
            "and restart the API."
        )

    # ----------------------------------------
    # Validate Text Input
    # ----------------------------------------

    if not title.strip() or len(title) > 200:

        raise HTTPException(
            400,
            "Enter a title of 1–200 characters."
        )

    # ----------------------------------------
    # Validate Uploaded Image
    # ----------------------------------------

    raw = await photo.read(
        10 * 1024 * 1024 + 1
    )

    if len(raw) > 10 * 1024 * 1024:

        raise HTTPException(
            413,
            "Photo exceeds 10 MB."
        )

    try:

        with Image.open(BytesIO(raw)) as im:

            if im.width * im.height > 25000000:
                raise ValueError()

            image = ImageOps.exif_transpose(
                im
            ).convert("RGB")

    except Exception:

        raise HTTPException(
            400,
            "Invalid or oversized image."
        )

    # ----------------------------------------
    # Prepare CLIP Inputs
    # ----------------------------------------

    inputs = processor(
        images=image,
        text=[title] if model.paired else None,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    # ----------------------------------------
    # Generate Model Prediction
    # ----------------------------------------

    with torch.inference_mode():

        im, tx = model.features(
            inputs.pixel_values,
            inputs.get("input_ids"),
            inputs.get("attention_mask")
        )

        probabilities = model(
            im,
            tx
        ).softmax(1)[0]

        values, indices = probabilities.topk(2)

    material = CLASSES[
        indices[0].item()
    ]

    score = values[0].item()

    # ----------------------------------------
    # Calgary Disposal Recommendations
    # ----------------------------------------

    # Provisional mappings only.
    # Ambiguous materials require official lookup.
    category = {
        "cardboard": "Blue",
        "battery": "Other"
    }.get(material)

    # ----------------------------------------
    # Uncertainty Detection
    # ----------------------------------------

    uncertain = (
        score < 0.75
        or (values[0] - values[1]).item() < 0.2
        or category is None
    )

    # ----------------------------------------
    # Return Prediction
    # ----------------------------------------

    return {
        "material": material,
        "category": category if not uncertain else None,
        "score": score,
        "uncertain": uncertain,
        "paired": model.paired,
        "url": (
            "https://www.calgary.ca/waste/"
            "what-goes-where.html"
        )
    }
