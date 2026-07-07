import numpy as np
import pytest
from PIL import Image

from src.dataset import ImageFolderFlat, get_train_val_loaders


@pytest.fixture
def temp_image_dir(tmp_path):
    for i in range(12):
        arr = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
        Image.fromarray(arr).save(tmp_path / f"img_{i}.png")
    return tmp_path


def test_dataset_length(temp_image_dir):
    ds = ImageFolderFlat(str(temp_image_dir), image_size=32)
    assert len(ds) == 12


def test_dataset_item_shape_and_range(temp_image_dir):
    ds = ImageFolderFlat(str(temp_image_dir), image_size=32)
    item = ds[0]
    assert item.shape == (3, 32, 32)
    # normalized to [-1, 1] since this project uses GANomaly (not [0,1])
    assert item.min() >= -1.0001 and item.max() <= 1.0001


def test_dataset_missing_dir_raises():
    with pytest.raises(FileNotFoundError):
        ImageFolderFlat("this/path/does/not/exist", image_size=32)


def test_train_val_split(temp_image_dir):
    train_loader, val_loader = get_train_val_loaders(
        data_dir=str(temp_image_dir), image_size=32, batch_size=2, val_split=0.25, seed=1
    )
    total = len(train_loader.dataset) + len(val_loader.dataset)
    assert total == 12
    assert len(val_loader.dataset) == 3
