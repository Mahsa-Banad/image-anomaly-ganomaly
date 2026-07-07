import torch

from src.model import Generator, Discriminator, Encoder, Decoder


def test_encoder_output_shape():
    enc = Encoder(channels=3, ndf=64, latent_dim=100)
    x = torch.rand(2, 3, 128, 128)
    z = enc(x)
    assert z.shape == (2, 100, 1, 1)


def test_decoder_output_shape():
    dec = Decoder(channels=3, ngf=64, latent_dim=100)
    z = torch.rand(2, 100, 1, 1)
    x_hat = dec(z)
    assert x_hat.shape == (2, 3, 128, 128)
    assert torch.all(x_hat >= -1) and torch.all(x_hat <= 1)  # Tanh range


def test_generator_forward_shapes():
    gen = Generator(channels=3, ngf=64, ndf=64, latent_dim=100)
    x = torch.rand(2, 3, 128, 128)
    x_hat, z, z_hat = gen(x)
    assert x_hat.shape == x.shape
    assert z.shape == z_hat.shape == (2, 100, 1, 1)


def test_discriminator_output_shapes():
    disc = Discriminator(channels=3, ndf=64)
    x = torch.rand(2, 3, 128, 128)
    score, feat = disc(x)
    assert score.shape == (2,)
    assert torch.all(score >= 0) and torch.all(score <= 1)  # Sigmoid range
    assert feat.dim() == 4  # feature map used for the feature-matching loss
