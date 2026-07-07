# GANomaly training loop.
# Generator loss = adversarial (feature matching) + contextual (L1) + encoder (L2)
# Discriminator loss = standard GAN BCE
import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from src.config import config
from src.dataset import get_train_val_loaders
from src.model import Generator, Discriminator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GANomaly")
    parser.add_argument("--data-dir", type=str, default=config.data_dir_good)
    parser.add_argument("--epochs", type=int, default=config.epochs)
    parser.add_argument("--batch-size", type=int, default=config.batch_size)
    parser.add_argument("--lr", type=float, default=config.lr)
    parser.add_argument("--no-bilateral-filter", action="store_true")
    return parser.parse_args()


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    train_loader, val_loader = get_train_val_loaders(
        data_dir=args.data_dir,
        image_size=config.image_size,
        batch_size=args.batch_size,
        val_split=config.val_split,
        seed=config.seed,
        use_bilateral_filter=not args.no_bilateral_filter,
    )
    logger.info(f"Bilateral filter: {'on' if not args.no_bilateral_filter else 'off'}")

    netG = Generator(config.channels, config.ngf, config.ndf, config.latent_dim).to(device)
    netD = Discriminator(config.channels, config.ndf).to(device)

    optG = optim.Adam(netG.parameters(), lr=args.lr, betas=(config.beta1, 0.999))
    optD = optim.Adam(netD.parameters(), lr=config.lr_d, betas=(config.beta1, 0.999))

    bce = nn.BCELoss()
    l1 = nn.L1Loss()
    l2 = nn.MSELoss()

    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    best_val_con_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        netG.train()
        netD.train()
        g_loss_sum = d_loss_sum = 0.0

        for real in train_loader:
            real = real.to(device)
            b = real.size(0)
            real_labels = torch.full((b,), config.label_smoothing, device=device)
            fake_labels = torch.zeros(b, device=device)

            # discriminator step
            fake, z, z_hat = netG(real)
            optD.zero_grad()
            score_real, _ = netD(real)
            score_fake, _ = netD(fake.detach())
            d_loss = bce(score_real, real_labels) + bce(score_fake, fake_labels)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(netD.parameters(), max_norm=5.0)
            optD.step()

            # generator step
            optG.zero_grad()
            _, feat_fake = netD(fake)
            _, feat_real = netD(real)

            loss_adv = l2(feat_fake, feat_real.detach())
            loss_con = l1(fake, real)
            loss_enc = l2(z_hat, z)

            g_loss = config.w_adv * loss_adv + config.w_con * loss_con + config.w_enc * loss_enc
            g_loss.backward()
            optG.step()

            g_loss_sum += g_loss.item() * b
            d_loss_sum += d_loss.item() * b

        n = len(train_loader.dataset)
        logger.info(f"Epoch {epoch}/{args.epochs} - G_loss={g_loss_sum / n:.4f} - D_loss={d_loss_sum / n:.4f}")

        # validation, just tracking contextual loss
        netG.eval()
        val_con = 0.0
        with torch.no_grad():
            for real in val_loader:
                real = real.to(device)
                fake, _, _ = netG(real)
                val_con += l1(fake, real).item() * real.size(0)
        val_con /= len(val_loader.dataset)
        logger.info(f"  val_contextual_loss={val_con:.4f}")

        if val_con < best_val_con_loss:
            best_val_con_loss = val_con
            torch.save(netG.state_dict(), config.generator_path)
            torch.save(netD.state_dict(), config.discriminator_path)
            logger.info(f"  saved best model to {config.checkpoint_dir}")

    logger.info("done training")


if __name__ == "__main__":
    train(parse_args())
