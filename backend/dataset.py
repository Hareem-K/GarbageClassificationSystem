
from pathlib import Path

import kagglehub


# ========================================
# Dataset Configuration
# ========================================

DATASET_ID = "mostafaabla/garbage-classification"


# ========================================
# Dataset Acquisition
# ========================================

def load_dataset():
    """Download and locate the Kaggle waste dataset."""

    dataset_path = Path(
        kagglehub.dataset_download(DATASET_ID)
    )

    data_dir = dataset_path / "garbage_classification"

    # Support either dataset directory structure
    if not data_dir.is_dir():
        data_dir = dataset_path

    if not (data_dir / "battery").is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}"
        )

    print(f"Dataset loaded from: {data_dir}")

    return data_dir


# ========================================
# Application Entry Point
# ========================================

if __name__ == "__main__":
    load_dataset()
