
# Image Anomaly Detection with GANomaly

Unsupervised anomaly detection on images using GANomaly (Akcay et al., 2018).
The model trains only on normal/defect-free images and flags anything it
can't reconstruct well in latent space as anomalous.

## How it works

```
Generator:  x --Encoder1--> z --Decoder--> x_hat --Encoder2--> z_hat
Discriminator: x or x_hat --> real/fake score + features (for feature-matching loss)
```

Anomaly score = ‖z − z_hat‖² (normalized). The model never sees defective
images during training, so it can't reproduce their latent representation
as well as it can for normal images — that gap is the signal.

A Bilateral Filter preprocessing step (`src/preprocessing.py`) runs before
training/inference: it removes noise while keeping edges intact, unlike a
plain Gaussian blur.

## Project structure

```
image-anomaly-ganomaly/
├── .github/workflows/ci-cd.yml   # lint + test + build/push Docker image
├── src/
│   ├── config.py         # all hyperparameters and paths
│   ├── preprocessing.py  # bilateral filter
│   ├── dataset.py        # DataLoader + preprocessing pipeline
│   ├── model.py          # Encoder / Decoder / Generator / Discriminator
│   ├── train.py          # training loop
│   ├── evaluate.py       # anomaly score, threshold, metrics
│   └── inference.py      # predict on a single image
├── api/main.py            # FastAPI service
├── scripts/
│   └── organize_mvtec.py  # organize a downloaded MVTec AD category into data/good & data/anomaly
├── tests/                  # unit tests
├── Dockerfile
└── requirements.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Getting data

This repo uses [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)
(CC BY-NC-SA 4.0, research use only). Download a category (e.g. via Kaggle:
`ipythonx/mvtec-ad`) and organize it:

```bash
python scripts/organize_mvtec.py --mvtec-dir /path/to/downloaded/mvtec --category bottle
```

This populates `data/good` (train images) and `data/anomaly` (all defect
types from the test set).

## Usage

```bash
# train
python -m src.train --data-dir data/good --epochs 100

# evaluate (prints threshold + precision/recall/f1/auc)
python -m src.evaluate --good-dir data/good --anomaly-dir data/anomaly

# predict on one image
python -m src.inference path/to/image.png --threshold 0.4 --score-min 0.0 --score-max 1.0

# serve via API
uvicorn api.main:app --reload
```

## Results


Category: `bottle`
Epochs: `100`

| Metric | Value |
|---|---|
| Threshold | 0.004826|
| Precision | 0.784|
| Recall | 0.635|
| F1 | 0.702|
| ROC-AUC | 0.831 |

## Notes

- GAN training can be unstable — if the discriminator wins too fast
  (d_loss near zero), try tuning the learning rate or the loss weights in
  `config.py`.
- `--no-bilateral-filter` disables the preprocessing step, useful for an
  ablation comparison.

## Reference

Akcay, S., Atapour-Abarghouei, A., & Breckon, T. P. (2018). *GANomaly:
Semi-Supervised Anomaly Detection via Adversarial Training.*
