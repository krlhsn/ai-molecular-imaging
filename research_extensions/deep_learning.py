"""Optional PyTorch segmentation models for synthetic PET-like images.

Includes a compact U-Net and a patch-token transformer segmentation model.
Training and testing use only procedurally generated phantoms. This is a
software demonstration, not clinical evidence or a validated medical model.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNetSegmenter(nn.Module):
    """Small U-Net-style model for one-channel 2D images."""

    def __init__(self, in_channels: int = 1, base_channels: int = 16):
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.bridge = ConvBlock(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)
        self.output = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        bridge = self.bridge(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(bridge), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


class PatchTransformerSegmenter(nn.Module):
    """Compact ViT-style patch encoder with a convolutional mask decoder."""

    def __init__(
        self,
        image_size: int = 96,
        patch_size: int = 8,
        embedding_dim: int = 64,
        heads: int = 4,
        layers: int = 2,
    ):
        super().__init__()
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.patch_embed = nn.Conv2d(
            1, embedding_dim, kernel_size=patch_size, stride=patch_size
        )
        self.position = nn.Parameter(
            torch.zeros(1, self.grid_size * self.grid_size, embedding_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=heads,
            dim_feedforward=embedding_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                embedding_dim, 32, kernel_size=patch_size, stride=patch_size
            ),
            nn.GELU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, x):
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"expected images of size {self.image_size}x{self.image_size}"
            )
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        tokens = self.encoder(tokens + self.position)
        features = tokens.transpose(1, 2).reshape(
            x.shape[0], -1, self.grid_size, self.grid_size
        )
        return self.decoder(features)


def _synthetic_dataset(n: int, dose: float, seed: int):
    from molimage import acquire, phantom

    rng = np.random.default_rng(seed)
    images = np.empty((n, 1, 96, 96), dtype=np.float32)
    masks = np.empty((n, 1, 96, 96), dtype=np.float32)
    for index in range(n):
        clean, mask = phantom(rng)
        noisy = acquire(clean, dose, rng)
        images[index, 0] = noisy.astype(np.float32)
        masks[index, 0] = mask.astype(np.float32)
    return torch.from_numpy(images), torch.from_numpy(masks)


def _mean_dice(logits, masks):
    predictions = torch.sigmoid(logits) >= 0.5
    references = masks >= 0.5
    intersection = (predictions & references).sum(dim=(1, 2, 3)).float()
    denominator = predictions.sum(dim=(1, 2, 3)) + references.sum(dim=(1, 2, 3))
    scores = torch.where(
        denominator == 0,
        torch.ones_like(denominator, dtype=torch.float32),
        2.0 * intersection / denominator.clamp_min(1),
    )
    return float(scores.mean().item())


def train_synthetic_segmenter(
    model_name: str = "unet",
    dose: float = 0.25,
    n_train: int = 160,
    n_test: int = 40,
    epochs: int = 8,
    batch_size: int = 8,
    seed: int = 7,
    device: str = "auto",
):
    """Train on generated phantoms and evaluate on a separate synthetic split."""
    if model_name not in {"unet", "transformer"}:
        raise ValueError("model_name must be 'unet' or 'transformer'")
    if dose <= 0 or n_train < 20 or n_test < 10 or epochs < 1 or batch_size < 1:
        raise ValueError("dose, dataset sizes, epochs and batch_size must be positive")
    torch.manual_seed(seed)
    np.random.seed(seed)
    selected_device = (
        "cuda" if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto" else device
    )
    if selected_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    x_train, y_train = _synthetic_dataset(n_train, dose, seed)
    x_test, y_test = _synthetic_dataset(n_test, dose, seed + 10000)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    if model_name == "unet":
        model = UNetSegmenter()
    else:
        model = PatchTransformerSegmenter()
    model.to(selected_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        model.train()
        for images, masks in loader:
            images = images.to(selected_device)
            masks = masks.to(selected_device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            probabilities = torch.sigmoid(logits)
            intersection = (probabilities * masks).sum(dim=(1, 2, 3))
            denominator = probabilities.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
            dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
            loss = bce(logits, masks) + dice_loss
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        predictions = []
        for start in range(0, n_test, batch_size):
            batch = x_test[start:start + batch_size].to(selected_device)
            predictions.append(model(batch).cpu())
        logits = torch.cat(predictions, dim=0)
        held_out_dice = _mean_dice(logits, y_test)

    return {
        "model": model,
        "metrics": {
            "model": model_name,
            "relative_dose": float(dose),
            "synthetic_train_samples": int(n_train),
            "synthetic_internal_test_samples": int(n_test),
            "epochs": int(epochs),
            "internal_test_dice": held_out_dice,
            "device": selected_device,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("unet", "transformer"), default="unet")
    parser.add_argument("--dose", type=float, default=0.25)
    parser.add_argument("--train-samples", type=int, default=160)
    parser.add_argument("--test-samples", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save", help="Optional path to save the trained state_dict")
    args = parser.parse_args()
    result = train_synthetic_segmenter(
        model_name=args.model,
        dose=args.dose,
        n_train=args.train_samples,
        n_test=args.test_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
    )
    if args.save:
        torch.save(result["model"].state_dict(), args.save)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
