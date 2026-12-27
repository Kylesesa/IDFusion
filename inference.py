"""Fuse paired visible and infrared images with a pretrained IDFusion generator."""

import argparse
from hashlib import sha256
from inspect import signature
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image

from idfusion import Generator
from idfusion.color import ycbcr_to_rgb
from idfusion.data import aligned_stems, index_images

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "IDFusion.pth"


def load_generator(path, device):
    """Load the generator from a standalone or full training checkpoint."""
    # PyTorch 1.11 predates the weights_only argument.
    options = (
        {"weights_only": True} if "weights_only" in signature(torch.load).parameters else {}
    )
    state = torch.load(path, map_location="cpu", **options)
    model = Generator()
    if any(name.startswith("G.") for name in state):
        # Older full checkpoints also contain unused branches and the frozen prior.
        state = {key: state["G." + key] for key in model.state_dict() if "G." + key in state}
    model.load_state_dict(state, strict=True)
    return model.to(device)


@torch.no_grad()
def fuse_pair(model, vi_path, ir_path, device):
    """Fuse luminance and restore the chroma of a color visible image."""
    with Image.open(vi_path) as image:
        color = image.mode not in ("1", "L", "I", "F", "I;16")
        if color:
            y, cb, cr = image.convert("RGB").convert("YCbCr").split()
        else:
            y = image.convert("L")
    with Image.open(ir_path) as image:
        ir = image.convert("L")
    if y.size != ir.size:
        raise ValueError(f"Image size mismatch for {vi_path.stem}: VI {y.size}, IR {ir.size}")

    def tensor(channel):
        return to_tensor(channel).unsqueeze(0).to(device)

    fused = model(tensor(y), tensor(ir))
    return ycbcr_to_rgb(fused, tensor(cb), tensor(cr)) if color else fused


def parse_args():
    parser = argparse.ArgumentParser(description="Fuse visible and infrared images.")
    parser.add_argument("--vi-dir", type=Path, required=True, help="Visible image directory")
    parser.add_argument("--ir-dir", type=Path, required=True, help="Infrared image directory")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for fused images (default: results)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Generator weights (default: checkpoints/IDFusion.pth)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device, e.g. cpu or cuda:0",
    )
    parser.add_argument(
        "--mode",
        choices=("historical", "eval"),
        default="historical",
        help="Use the benchmark settings (default) or standard evaluation mode",
    )
    parser.add_argument(
        "--seed", type=int, default=20260716, help="Base seed for historical mode"
    )
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    if args.output_dir.resolve() in (args.vi_dir.resolve(), args.ir_dir.resolve()):
        parser.error("Choose an output folder separate from the source images.")
    return args


def main():
    args = parse_args()
    vi, ir = index_images(args.vi_dir), index_images(args.ir_dir)
    stems = aligned_stems(vi, ir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.deterministic = True
    model = load_generator(args.checkpoint, args.device)
    # Benchmark inference uses per-image BatchNorm statistics and stochastic depth.
    model.train(args.mode == "historical")
    for i, stem in enumerate(stems, 1):
        if model.training:
            # Seed by filename so processing order does not affect the result.
            offset = int.from_bytes(sha256(stem.encode()).digest()[:4], "big")
            torch.manual_seed((args.seed + offset) % (2**31))
        fused = fuse_pair(model, vi[stem], ir[stem], args.device)
        if not torch.isfinite(fused).all():
            raise FloatingPointError(f"Non-finite output for {stem}")
        save_image(fused, str(args.output_dir / vi[stem].name))
        print(f"[{i}/{len(stems)}] {vi[stem].name}", flush=True)


if __name__ == "__main__":
    main()
