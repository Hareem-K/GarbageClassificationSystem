
import argparse
import csv
import hashlib
import json
import random

from pathlib import Path

import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from model import Model, CLASSES, MODEL_ID, CLIPProcessor
from dataset import load_dataset


# ========================================
# Project Configuration
# ========================================

HERE = Path(__file__).resolve().parent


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
        default=None,
        help="Optional local dataset directory"
    )

    parser.add_argument(
        "--captions",
        type=Path,
        help="CSV containing path and caption columns"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    args = parser.parse_args()

    # Set random seeds for reproducibility
    random.seed(42)
    torch.manual_seed(42)

    # ----------------------------------------
    # Dataset Acquisition
    # ----------------------------------------

    # Automatically retrieve Kaggle dataset
    # if a local dataset was not provided
    if args.data is None:
        args.data = load_dataset()

    # ----------------------------------------
    # Load Optional Text Captions
    # ----------------------------------------

    captions = {}

    if args.captions:

        with args.captions.open(
            encoding="utf-8-sig"
        ) as f:

            captions = {
                row["path"]: row["caption"].strip()
                for row in csv.DictReader(f)
            }

    # ----------------------------------------
    # Dataset Loading and Deduplication
    # ----------------------------------------

    rows = []
    labels = []
    groups = []
    seen = {}

    duplicates = 0
    conflicting_hashes = set()
    conflicts = []

    for y, category in enumerate(CLASSES):

        folder = args.data / category

        if not folder.is_dir():
            raise ValueError(
                f"Missing class folder: {folder}"
            )

        for p in sorted(folder.rglob("*")):

            # Only process supported image formats
            if p.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
                ".webp"
            }:
                continue

            # Detect exact duplicate images
            digest = hashlib.sha256(
                p.read_bytes()
            ).hexdigest()

            if digest in seen:

                duplicates += 1

                # Identify duplicate images with conflicting labels
                if seen[digest] != y:

                    conflicting_hashes.add(digest)

                    conflicts.append({
                        "image": str(p.relative_to(args.data)),
                        "original_class": CLASSES[seen[digest]],
                        "conflicting_class": category,
                        "hash": digest
                    })

                    print(
                        f"Conflicting duplicate detected: {p.name}"
                    )

                continue

            seen[digest] = y

            # Retrieve independently supplied caption
            caption = captions.get(
                p.relative_to(args.data).as_posix(),
                ""
            )

            # Require captions for multimodal training
            if args.captions and not caption:
                continue

            rows.append((p, caption))
            labels.append(y)
            groups.append(digest)

    
    # ----------------------------------------
    # Remove Conflicting Samples
    # ----------------------------------------

    valid_indices = [
        i
        for i, digest in enumerate(groups)
        if digest not in conflicting_hashes
    ]

    rows = [rows[i] for i in valid_indices]
    labels = [labels[i] for i in valid_indices]
    groups = [groups[i] for i in valid_indices]

    # Display dataset cleaning summary
    print("\nDataset Cleaning Summary")
    print("------------------------")
    print(f"Duplicate copies removed: {duplicates}")
    print(f"Conflicting image groups: {len(conflicting_hashes)}")
    print(f"Clean dataset size: {len(rows)}")

    # Save dataset quality report
    cleaning_report = {
        "duplicates_removed": duplicates,
        "conflicting_groups_removed": len(conflicting_hashes),
        "remaining_images": len(rows),
        "conflicts": conflicts,
        "class_distribution": {
            category: labels.count(i)
            for i, category in enumerate(CLASSES)
        }
    }

    (HERE / "dataset_report.json").write_text(
        json.dumps(cleaning_report, indent=2)
    )


    # Ensure sufficient samples per class
    if any(
        labels.count(y) < 5
        for y in range(len(CLASSES))
    ):
        raise ValueError(
            "Need at least five distinct images per class "
            "after filtering"
        )

    print(f"Total images: {len(rows)}")

    # ----------------------------------------
    # Training, Validation and Test Splits
    # ----------------------------------------

    folds = list(
        StratifiedGroupKFold(
            5,
            shuffle=True,
            random_state=42
        ).split(
            rows,
            labels,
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

    print(f"Training samples: {len(train)}")
    print(f"Validation samples: {len(val)}")
    print(f"Testing samples: {len(test)}")

    # ----------------------------------------
    # Model Initialization
    # ----------------------------------------

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    model = Model(
        paired=bool(args.captions)
    ).to(device)

    processor = CLIPProcessor.from_pretrained(
        MODEL_ID
    )

    # ----------------------------------------
    # Extract and Cache CLIP Embeddings
    # ----------------------------------------

    images = []
    texts = []

    # Frozen embeddings are extracted once,
    # then reused during classifier training
    for start in range(
        0,
        len(rows),
        args.batch_size
    ):

        batch = rows[
            start:start + args.batch_size
        ]

        pics = []

        # Load and preprocess images
        for path, _ in batch:

            with Image.open(path) as im:

                pics.append(
                    ImageOps.exif_transpose(im)
                    .convert("RGB")
                )

        # Prepare CLIP model inputs
        inputs = processor(
            images=pics,
            text=(
                [caption for _, caption in batch]
                if args.captions
                else None
            ),
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(device)

        # Extract pretrained embeddings
        im, tx = model.features(
            inputs.pixel_values,
            inputs.get("input_ids"),
            inputs.get("attention_mask")
        )

        images.append(im.cpu())

        texts.append(
            tx.cpu()
            if tx is not None
            else torch.zeros_like(im.cpu())
        )

        print(
            f"Encoded "
            f"{min(start + len(batch), len(rows))}"
            f"/{len(rows)}",
            flush=True
        )

    # Combine cached embeddings
    image = torch.cat(images)
    text = torch.cat(texts)
    target = torch.tensor(labels)

    # ----------------------------------------
    # Data Loader
    # ----------------------------------------

    def loader(indices, shuffle=False):

        return DataLoader(
            TensorDataset(
                image[indices],
                text[indices],
                target[indices]
            ),
            batch_size=args.batch_size,
            shuffle=shuffle
        )

    # ----------------------------------------
    # Model Evaluation
    # ----------------------------------------

    def evaluate(head, indices, mode):

        head.eval()

        ys = []
        ps = []

        with torch.no_grad():

            for im, tx, y in loader(indices):

                # Image-only feature ablation
                if mode == "image":
                    tx.zero_()

                # Text-only feature ablation
                if mode == "text":
                    im.zero_()

                predictions = head(
                    im.to(device),
                    tx.to(device)
                ).argmax(1)

                ps.extend(
                    predictions.cpu().tolist()
                )

                ys.extend(y.tolist())

        # Classification metrics
        report = classification_report(
            ys,
            ps,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            output_dict=True,
            zero_division=0
        )

        # Confusion matrix
        matrix = confusion_matrix(
            ys,
            ps,
            labels=list(range(len(CLASSES)))
        ).tolist()

        return {
            "report": report,
            "confusion_matrix": matrix
        }

    # ----------------------------------------
    # Training Configuration
    # ----------------------------------------

    optimizer = torch.optim.AdamW(
        model.head.parameters(),
        lr=0.001
    )

    best = -1
    stale = 0

    mode = (
        "both"
        if args.captions
        else "image"
    )

    checkpoint_path = HERE / "clip_weights.pt"

    # ----------------------------------------
    # Model Training Loop
    # ----------------------------------------

    for epoch in range(args.epochs):

        model.head.train()

        for im, tx, y in loader(train, True):

            # Random modality dropout during
            # multimodal training
            if args.captions:

                tx[
                    torch.rand(len(tx)) < 0.15
                ] = 0

                im[
                    torch.rand(len(im)) < 0.15
                ] = 0

            optimizer.zero_grad()

            # Forward pass
            predictions = model(
                im.to(device),
                tx.to(device)
            )

            # Calculate classification loss
            loss = torch.nn.functional.cross_entropy(
                predictions,
                y.to(device)
            )

            # Backpropagation
            loss.backward()
            optimizer.step()

        # Evaluate validation performance
        validation_results = evaluate(
            model,
            val,
            mode
        )

        score = validation_results[
            "report"
        ]["macro avg"]["f1-score"]

        print(
            f"Epoch {epoch + 1}: "
            f"validation macro F1={score:.4f}"
        )

        # Save best-performing classifier
        if score > best:

            best = score
            stale = 0

            torch.save(
                {
                    "head": model.head.state_dict(),
                    "paired": model.paired,
                    "classes": CLASSES
                },
                checkpoint_path
            )

        else:

            stale += 1

            # Early stopping
            if stale >= 5:
                print("Early stopping triggered.")
                break

    # ----------------------------------------
    # Load Best Model Checkpoint
    # ----------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.head.load_state_dict(
        checkpoint["head"]
    )

    # ----------------------------------------
    # Final Testing and Modality Ablation
    # ----------------------------------------

    modes = (
        ["both", "image", "text"]
        if args.captions
        else ["image"]
    )

    results = {
        mode: evaluate(model, test, mode)
        for mode in modes
    }

    # ----------------------------------------
    # Save Evaluation Metrics
    # ----------------------------------------

    (HERE / "metrics.json").write_text(
        json.dumps(results, indent=2)
    )

    # ----------------------------------------
    # Save Dataset Splits
    # ----------------------------------------

    split_records = {
        name: [
            rows[i][0]
            .relative_to(args.data)
            .as_posix()
            for i in indices
        ]
        for name, indices in [
            ("train", train),
            ("validation", val),
            ("test", test)
        ]
    }

    (HERE / "splits.json").write_text(
        json.dumps(split_records, indent=2)
    )

    print(json.dumps(results, indent=2))


# ========================================
# Application Entry Point
# ========================================

if __name__ == "__main__":
    main()
