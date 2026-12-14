
from pathlib import Path
from io import BytesIO

from fastapi import (
    FastAPI,
    File,
    Form,
    UploadFile,
    HTTPException
)

from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

from model import *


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
# Load Trained Baseline Model
# ========================================

path = Path(__file__).with_name(
    "weights.pt"
)

model = None
vocab = {}

if path.exists():

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    vocab = checkpoint["vocab"]

    assert checkpoint["classes"] == CLASSES

    model = Model(len(vocab) + 1)

    model.load_state_dict(
        checkpoint["state"]
    )

    model.eval()


# ========================================
# Health Check Endpoint
# ========================================

@app.get("/health")
def health():

    return {
        "ready": model is not None
    }


# ========================================
# Waste Prediction Endpoint
# ========================================

@app.post("/predict")
async def predict(
    photo: UploadFile = File(...),
    title: str = Form(...)
):

    # Validate model availability
    if model is None:

        raise HTTPException(
            503,
            "Model not trained yet. "
            "Run python train.py and restart the API."
        )

    # Validate title
    if not title.strip() or len(title) > 200:

        raise HTTPException(
            400,
            "Enter a title of 1–200 characters."
        )

    # Validate image size
    raw = await photo.read(
        10 * 1024 * 1024 + 1
    )

    if len(raw) > 10 * 1024 * 1024:

        raise HTTPException(
            413,
            "Photo exceeds 10 MB."
        )

    # Load and preprocess image
    try:

        with Image.open(BytesIO(raw)) as im:

            if im.width * im.height > 25000000:

                raise ValueError()

            x = transform()(
                ImageOps.exif_transpose(im)
                .convert("RGB")
            ).unsqueeze(0)

    except Exception:

        raise HTTPException(
            400,
            "Invalid or oversized image."
        )

    # Generate prediction
    with torch.inference_mode():

        probabilities = model(
            x,
            encode(title, vocab).unsqueeze(0)
        ).softmax(1)[0]

        values, indices = probabilities.topk(2)

    category = CLASSES[
        indices[0].item()
    ]

    score = values[0].item()

    # Determine prediction uncertainty
    uncertain = (
        score < 0.75
        or (values[0] - values[1]).item() < 0.2
    )

    # Determine disposal information URL
    url = (
        "https://www.calgary.ca/waste/"
        "what-goes-where/household-packaging-boxes.html"
        if category == "Blue"
        and title.lower().strip() in [
            "cardboard box",
            "cardboard boxes",
            "packaging box"
        ]
        else
        "https://www.calgary.ca/waste/"
        "what-goes-where.html"
    )

    # Return classification result
    return {
        "category": category,
        "score": score,
        "uncertain": uncertain,
        "url": url
    }
