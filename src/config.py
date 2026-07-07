from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    # Paths
    data_dir_good: str = "data/good"
    data_dir_anomaly: str = "data/anomaly"
    checkpoint_dir: str = "checkpoints"
    generator_ckpt: str = "generator.pth"
    discriminator_ckpt: str = "discriminator.pth"

    # Image
    image_size: int = 128
    channels: int = 3

    # Preprocessing 
    use_bilateral_filter: bool = True
    bilateral_diameter: int = 9
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0

    # Architecture
    latent_dim: int = 100
    ngf: int = 64          # base number of Generator filters
    ndf: int = 64          # base number of Discriminator filters

    # Training
    batch_size: int = 32
    epochs: int = 100
    lr: float = 2e-4
    lr_d: float = 5e-5
    beta1: float = 0.5     # Adam beta1, helps stabilize GAN training
    val_split: float = 0.1
    seed: int = 42
    label_smoothing: float = 0.9

    # Generator loss weights 
    w_adv: float = 1.0     # adversarial loss weight
    w_con: float = 20.0    # contextual (L1) loss weight
    w_enc: float = 1.0     # encoder (latent) loss weight

    # Evaluation thresholding
    threshold_percentile: float = 95.0

    @property
    def generator_path(self) -> Path:
        return Path(self.checkpoint_dir) / self.generator_ckpt

    @property
    def discriminator_path(self) -> Path:
        return Path(self.checkpoint_dir) / self.discriminator_ckpt


config = Config()
