
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

from src.config import config
from src.preprocessing import bilateral_filter_image

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class BilateralFilterTransform:
    """A torchvision-compatible transform that applies a Bilateral Filter to a PIL image.

    Must be placed before ToTensor in a Compose pipeline, since it operates
    on a uint8 array.
    """

    def __init__(
        self,
        diameter: int = config.bilateral_diameter,
        sigma_color: float = config.bilateral_sigma_color,
        sigma_space: float = config.bilateral_sigma_space,
    ):
        self.diameter = diameter
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img.convert("RGB"))
        filtered = bilateral_filter_image(
            arr, diameter=self.diameter, sigma_color=self.sigma_color, sigma_space=self.sigma_space
        )
        return Image.fromarray(filtered)


class ImageFolderFlat(Dataset):
    """A simple Dataset that reads every image inside a folder (no labels).

    Before conversion to a tensor, a Bilateral Filter preprocessing step is
    applied to each image to remove noise while preserving edges (important
    for anomaly detection).
    """

    def __init__(
        self, root: str, image_size: int = 128, use_bilateral_filter: bool = config.use_bilateral_filter
    ):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Data path not found: {self.root}")

        self.paths = sorted(
            p for p in self.root.iterdir() if p.suffix.lower() in IMG_EXTENSIONS
        )
        if len(self.paths) == 0:
            raise ValueError(f"No images found in {self.root}.")

        steps = [transforms.Resize((image_size, image_size))]
        if use_bilateral_filter:
            steps.append(BilateralFilterTransform())
        # Normalize to [-1, 1] since the Generator uses Tanh at its output
        steps += [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
        self.transform = transforms.Compose(steps)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)


def get_train_val_loaders(
    data_dir: str,
    image_size: int,
    batch_size: int,
    val_split: float = 0.1,
    seed: int = 42,
    use_bilateral_filter: bool = config.use_bilateral_filter,
) -> Tuple[DataLoader, DataLoader]:
    """Split the normal data into train/val and return DataLoaders."""
    dataset = ImageFolderFlat(data_dir, image_size=image_size, use_bilateral_filter=use_bilateral_filter)

    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader
