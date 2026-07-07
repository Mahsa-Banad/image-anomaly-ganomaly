# anomaly score = L2 distance between z and z_hat (not row pixel error)
import argparse
import logging

import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

from src.config import config
from src.dataset import ImageFolderFlat
from src.model import Generator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GANomaly")
    parser.add_argument("--good-dir", type=str, default=config.data_dir_good)
    parser.add_argument("--anomaly-dir", type=str, default=config.data_dir_anomaly)
    parser.add_argument("--generator-ckpt", type=str, default=str(config.generator_path))
    parser.add_argument(
        "--no-bilateral-filter",
        action="store_true",
        help="Disable Bilateral Filter preprocessing (must match the training setting)",
    )
    return parser.parse_args()


@torch.no_grad()
def compute_anomaly_scores(model: Generator, dataset: ImageFolderFlat, device: torch.device) -> np.ndarray:
    scores = []
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
    for batch in loader:
        batch = batch.to(device)
        _, z, z_hat = model(batch)
        # normalized L2 distance between z and z_hat, per sample in the batch
        dist = torch.mean((z - z_hat) ** 2, dim=[1, 2, 3])
        scores.append(dist.cpu().numpy())
    return np.concatenate(scores)


def evaluate(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Generator(config.channels, config.ngf, config.ndf, config.latent_dim).to(device)
    model.load_state_dict(torch.load(args.generator_ckpt, map_location=device))
    model.eval()

    use_bf = not args.no_bilateral_filter
    good_ds = ImageFolderFlat(args.good_dir, image_size=config.image_size, use_bilateral_filter=use_bf)
    anomaly_ds = ImageFolderFlat(args.anomaly_dir, image_size=config.image_size, use_bilateral_filter=use_bf)

    good_scores = compute_anomaly_scores(model, good_ds, device)
    anomaly_scores = compute_anomaly_scores(model, anomaly_ds, device)

    # Normalize scores to [0, 1] as in the original GANomaly paper (min-max over the whole set)
    all_scores = np.concatenate([good_scores, anomaly_scores])
    s_min, s_max = all_scores.min(), all_scores.max()
    norm = lambda s: (s - s_min) / (s_max - s_min + 1e-12)
    good_norm, anomaly_norm = norm(good_scores), norm(anomaly_scores)

    threshold = float(np.percentile(good_norm, config.threshold_percentile))
    logger.info(f"Anomaly score threshold (percentile {config.threshold_percentile}): {threshold:.6f}")

    y_true = np.concatenate([np.zeros_like(good_norm), np.ones_like(anomaly_norm)])
    y_scores = np.concatenate([good_norm, anomaly_norm])
    y_pred = (y_scores > threshold).astype(int)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_scores)

    logger.info(f"Precision={precision:.3f}  Recall={recall:.3f}  F1={f1:.3f}  ROC-AUC={auc:.3f}")
    return {
        "threshold": threshold,
        "score_min": float(s_min),
        "score_max": float(s_max),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
    }


if __name__ == "__main__":
    evaluate(parse_args())
