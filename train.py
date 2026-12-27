"""Train the fusion network using cached Diff-Retinex supervision."""

import argparse
from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader

from idfusion import Generator
from idfusion.color import rgb_to_ycbcr
from idfusion.data import FusionTrainDataset
from idfusion.loss import FusionLoss


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train IDFusion with cached Diff-Retinex priors."
    )
    parser.add_argument("--vi-dir", type=Path, default=Path("train/vi"))
    parser.add_argument("--ir-dir", type=Path, default=Path("train/ir"))
    parser.add_argument(
        "--enhanced-y-dir",
        type=Path,
        default=Path("train/Y_en"),
        help="Enhanced visible luminance images",
    )
    parser.add_argument(
        "--illumination-dir",
        type=Path,
        default=Path("train/L"),
        help="Raw illumination maps (.npy)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument(
        "--lr-gamma", type=float, default=0.9, help="Learning rate multiplier per epoch"
    )
    parser.add_argument(
        "--loss-gamma", type=float, default=0.4, help="Lower bound for each modality weight"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    if args.workers < 0:
        parser.error("Worker count cannot be negative.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    dataset = FusionTrainDataset(
        args.vi_dir, args.ir_dir, args.enhanced_y_dir, args.illumination_dir
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = Generator().to(device)
    criterion = FusionLoss(gamma=args.loss_gamma).to(device)
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = ExponentialLR(optimizer, gamma=args.lr_gamma)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    for epoch in range(1, args.epochs + 1):
        for step, batch in enumerate(loader, 1):
            vi, ir, enhanced_y, illumination = (x.to(device, non_blocking=True) for x in batch)
            # The generator sees only original luminance and infrared inputs.
            visible_y, _, _ = rgb_to_ycbcr(vi)
            optimizer.zero_grad()
            fused = model(visible_y, ir)
            loss, _, _ = criterion(enhanced_y, ir, fused, illumination)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
            loss.backward()
            optimizer.step()
            if step % 50 == 0 or step == len(loader):
                print(
                    f"Epoch {epoch}/{args.epochs}  Step {step}/{len(loader)}  "
                    f"Loss {loss.item():.4f}"
                )
        scheduler.step()
        torch.save(model.state_dict(), args.output_dir / f"epoch_{epoch:02d}.pth")


if __name__ == "__main__":
    main()
