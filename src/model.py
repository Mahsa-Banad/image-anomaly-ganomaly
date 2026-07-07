"""
#GANomaly architecture (Akcay et al., 2018).

Key idea: the Generator is made of three parts:
    Encoder1 (E1): input image x -> latent vector z
    Decoder  (D) : z -> reconstructed image x_hat
    Encoder2 (E2): x_hat -> latent vector z_hat

The model is trained only on "normal" images. The assumption is that for
normal data, Encoder2 can reproduce roughly the same latent vector (z) from
the reconstruction, so ||z - z_hat|| stays small. For anomalous images
(never seen by the model), this latent distance becomes larger, and that
is our Anomaly Score (not just pixel-wise reconstruction error like a plain
Autoencoder).

The Discriminator is a DCGAN-style network that is also used for a
feature-matching loss (via its second-to-last layer's output).
"""
import torch
import torch.nn as nn


def _weights_init(m: nn.Module) -> None:
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class Encoder(nn.Module):
    """128x128 image -> latent vector of size latent_dim (1x1 spatially)."""

    def __init__(self, channels: int = 3, ndf: int = 64, latent_dim: int = 100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, ndf, 4, 2, 1, bias=False),          # 128 -> 64
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),           # 64 -> 32
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),       # 32 -> 16
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),       # 16 -> 8
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 8, ndf * 8, 4, 2, 1, bias=False),       # 8 -> 4
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 8, latent_dim, 4, 1, 0, bias=False),    # 4 -> 1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Decoder(nn.Module):
    """Latent vector (1x1) -> reconstructed 128x128 image."""

    def __init__(self, channels: int = 3, ngf: int = 64, latent_dim: int = 100):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, ngf * 8, 4, 1, 0, bias=False),   # 1 -> 4
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(ngf * 8, ngf * 8, 4, 2, 1, bias=False),      # 4 -> 8
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),      # 8 -> 16
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),      # 16 -> 32
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),         # 32 -> 64
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(ngf, channels, 4, 2, 1, bias=False),        # 64 -> 128
            nn.Tanh(),  # output in [-1, 1], matching the input normalization
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Generator(nn.Module):
    """E1 -> Decoder -> E2. Returns three outputs: reconstructed image, z, z_hat."""

    def __init__(self, channels: int = 3, ngf: int = 64, ndf: int = 64, latent_dim: int = 100):
        super().__init__()
        self.encoder1 = Encoder(channels, ndf, latent_dim)
        self.decoder = Decoder(channels, ngf, latent_dim)
        self.encoder2 = Encoder(channels, ndf, latent_dim)
        self.apply(_weights_init)

    def forward(self, x: torch.Tensor):
        z = self.encoder1(x)
        x_hat = self.decoder(z)
        z_hat = self.encoder2(x_hat)
        return x_hat, z, z_hat


class Discriminator(nn.Module):
    """DCGAN-style discriminator. Besides the real/fake score, it also
    returns the intermediate feature map for the feature-matching loss."""

    def __init__(self, channels: int = 3, ndf: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, ndf, 4, 2, 1, bias=False),          # 128 -> 64
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),           # 64 -> 32
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),       # 32 -> 16
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),       # 16 -> 8
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 8, ndf * 8, 4, 2, 1, bias=False),       # 8 -> 4
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),             # 4 -> 1
            nn.Sigmoid(),
        )
        self.apply(_weights_init)

    def forward(self, x: torch.Tensor):
        feat = self.features(x)
        score = self.classifier(feat).view(-1)
        return score, feat
