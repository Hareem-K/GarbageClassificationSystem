
import argparse
import random
import json
import hashlib

from pathlib import Path
from collections import Counter

import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader

from model import *


# ========================================
# Project Configuration
# ========================================

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


# ========================================
# Custom Waste Dataset
# ========================================

class Waste(Dataset):

    def __init__(self, rows, vocab, train=False):

        self.rows = rows
        self.vocab = vocab
        self.tf = transform(train)
        self.train = train

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, i):

        p, y = self.rows[i]

        # Extract description from filename
        title = p.stem.replace("_", " ")

        # Load and preprocess image
        with Image.open(p) as im:

            x = self.tf(
                ImageOps.exif_transpose(im)
                .convert("RGB")
            )

        # Encode text
        t = encode(title, self.vocab)

        # Text modality dropout
        if self.train and random.random() < 0.25:

            t.zero_()

        return x, t, y


# ========================================
# Main Training Pipeline
# ========================================

def main():

    # ----------------------------------------
    # Command-Line Arguments
    # ----------------------------------------

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "original"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15
    )

    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)

    # ----------------------------------------
    # Dataset Loading and Deduplication
    # ----------------------------------------

    rows = []
    groups = []
    seen = {}

    for y, c in enumerate(CLASSES):

        for p in sorted(
            (args.data / c).glob("*")
        ):

            if p.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png"
            }:
                continue

            h = hashlib.sha256(
                p.read_bytes()
            ).hexdigest()

            if h in seen:

                if seen[h] != y:

                    raise ValueError(
                        f"Conflicting duplicate: {p}"
                    )

                continue

            seen[h] = y

            rows.append((p, y))

            groups.append(
                " ".join(tokens(p.stem))
            )

    # ----------------------------------------
    # Dataset Splitting
    # ----------------------------------------

    folds = list(
        StratifiedGroupKFold(
            5,
            shuffle=True,
            random_state=42
        ).split(
            rows,
            [y for _, y in rows],
            groups
        )
    )

    test = folds[0][1]
    val = folds[1][1]

    train = sorted(
        set(range(len(rows)))
        - set(test)
        - set(val)
    )

    splits = [
        [rows[i] for i in ix]
        for ix in [train, val, test]
    ]

    for s in splits:

        print(
            "Split:",
            Counter(
                CLASSES[y]
                for _, y in s
            )
        )

    # ----------------------------------------
    # Build Training Vocabulary
    # ----------------------------------------

    vocab = {
        t: i
        for i, t in enumerate(
            sorted({
                t
                for p, _ in splits[0]
                for t in tokens(p.stem)
            })
        )
    }

    # ----------------------------------------
    # Model Configuration
    # ----------------------------------------

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = Model(
        len(vocab) + 1,
        True
    ).to(device)

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=0.001
    )

    loss_function = nn.CrossEntropyLoss()

    loaders = [
        DataLoader(
            Waste(s, vocab, i == 0),
            batch_size=16,
            shuffle=i == 0
        )
        for i, s in enumerate(splits)
    ]

    # ----------------------------------------
    # Model Evaluation
    # ----------------------------------------

    def evaluate(loader, mode="both"):

        model.eval()

        ys = []
        ps = []

        with torch.no_grad():

            for x, t, y in loader:

                if mode == "image":
                    t.zero_()

                if mode == "text":
                    x.zero_()

                predictions = model(
                    x.to(device),
                    t.to(device)
                ).argmax(1)

                ps.extend(
                    predictions.cpu().tolist()
                )

                ys.extend(y.tolist())

        report = classification_report(
            ys,
            ps,
            labels=list(range(4)),
            target_names=CLASSES,
            zero_division=0,
            output_dict=True
        )

        matrix = confusion_matrix(
            ys,
            ps,
            labels=list(range(4))
        ).tolist()

        return report, matrix

    # ----------------------------------------
    # Model Training Loop
    # ----------------------------------------

    best = -1

    # Keep baseline weights separate
    path = HERE / "weights.pt"

    for epoch in range(args.epochs):

        model.train()

        for x, t, y in loaders[0]:

            optimizer.zero_grad()

            loss = loss_function(
                model(
                    x.to(device),
                    t.to(device)
                ),
                y.to(device)
            )

            loss.backward()
            optimizer.step()

        # Validation performance
        report, _ = evaluate(loaders[1])

        score = report[
            "macro avg"
        ]["f1-score"]

        print(epoch + 1, score)

        # Save best checkpoint
        if score > best:

            best = score

            torch.save(
                {
                    "state": model.state_dict(),
                    "vocab": vocab,
                    "classes": CLASSES
                },
                path
            )

    # ----------------------------------------
    # Load Best Model
    # ----------------------------------------

    model.load_state_dict(
        torch.load(
            path,
            map_location=device,
            weights_only=True
        )["state"]
    )

    # ----------------------------------------
    # Final Testing and Ablation
    # ----------------------------------------

    results = {
        mode: dict(
            zip(
                ["report", "confusion_matrix"],
                evaluate(loaders[2], mode)
            )
        )
        for mode in [
            "both",
            "image",
            "text"
        ]
    }

    # ----------------------------------------
    # Save Baseline Evaluation Metrics
    # ----------------------------------------

    (HERE / "metrics.json").write_text(
        json.dumps(results, indent=2)
    )

    print(
        json.dumps(results, indent=2)
    )


# ========================================
# Application Entry Point
# ========================================

if __name__ == "__main__":
    main()
