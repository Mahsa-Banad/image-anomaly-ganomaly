
from typing import Dict

import torch
from PIL import Image
from torchvision import transforms

from src.config import config
from src.dataset import BilateralFilterTransform
from src.model import Generator

_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path: str = None) -> Generator:
    global _model
    if _model is None:
        path = checkpoint_path or str(config.generator_path)
        model = Generator(config.channels, config.ngf, config.ndf, config.latent_dim).to(_device)
        model.load_state_dict(torch.load(path, map_location=_device))
        model.eval()
        _model = model
    return _model


@torch.no_grad()
def predict_image(
    image_path: str,
    threshold: float,
    score_min: float,
    score_max: float,
    checkpoint_path: str = None,
) -> Dict:
    """Returns: {'raw_score', 'normalized_score', 'is_anomaly', 'threshold'}"""
    model = load_model(checkpoint_path)

    steps = [transforms.Resize((config.image_size, config.image_size))]
    if config.use_bilateral_filter:
        steps.append(BilateralFilterTransform())
    steps += [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
    transform = transforms.Compose(steps)

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(_device)

    _, z, z_hat = model(tensor)
    raw_score = torch.mean((z - z_hat) ** 2).item()
    normalized = (raw_score - score_min) / (score_max - score_min + 1e-12)

    return {
        "raw_score": raw_score,
        "normalized_score": normalized,
        "is_anomaly": normalized > threshold,
        "threshold": threshold,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=str)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--score-min", type=float, required=True)
    parser.add_argument("--score-max", type=float, required=True)
    args = parser.parse_args()

    result = predict_image(args.image, args.threshold, args.score_min, args.score_max)
    print(result)
