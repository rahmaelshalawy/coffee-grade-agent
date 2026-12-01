# Working with data: ImageFolder, transforms, DataLoader (course: "Working with Data")
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from config import DATA_DIR, IMG_SIZE, BATCH_SIZE, MEAN, STD


def clean_hidden_folders():
    # Colab creates .ipynb_checkpoints folders, which ImageFolder mistakes for classes
    for p in Path(DATA_DIR).rglob(".ipynb_checkpoints"):
        if p.is_dir():
            shutil.rmtree(p)


def get_transforms():
    """Returns (train, test, flip_horizontal, flip_vertical)."""
    resize = v2.Resize((IMG_SIZE, IMG_SIZE))
    to_tensor = [v2.ToImage(), resize]
    normalize = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]

    train_tf = v2.Compose(to_tensor + [
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomRotation(20),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    ] + normalize)
    test_tf = v2.Compose(to_tensor + normalize)
    flip_h = v2.Compose(to_tensor + [v2.RandomHorizontalFlip(p=1.0)] + normalize)
    flip_v = v2.Compose(to_tensor + [v2.RandomVerticalFlip(p=1.0)] + normalize)
    return train_tf, test_tf, flip_h, flip_v


def get_dataloaders():
    train_tf, test_tf, _, _ = get_transforms()
    train_data = datasets.ImageFolder(str(DATA_DIR / "train"), transform=train_tf)
    val_data = datasets.ImageFolder(str(DATA_DIR / "val"), transform=test_tf)
    test_data = datasets.ImageFolder(str(DATA_DIR / "test"), transform=test_tf)

    train_dl = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_data, batch_size=BATCH_SIZE, num_workers=2)
    test_dl = DataLoader(test_data, batch_size=BATCH_SIZE, num_workers=2)
    return train_dl, val_dl, test_dl, train_data.classes
