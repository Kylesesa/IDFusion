"""Pair source images and cached training data by filename stem."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


def index_images(folder, suffixes=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
    """Index one directory, rejecting ambiguous names such as 001.jpg and 001.png."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Input directory not found: {folder}")
    files = {}
    for path in folder.iterdir():
        if (
            path.name.startswith(".")
            or path.suffix.lower() not in suffixes
            or not path.is_file()
        ):
            continue
        if path.stem in files:
            raise ValueError(f"Duplicate filename stem {path.stem!r} in {folder}")
        files[path.stem] = path
    if not files:
        raise ValueError(f"No matching files in {folder}")
    return files


def aligned_stems(first, *others):
    """Require a complete one-to-one match across all input directories."""
    stems = set(first)
    for files in others:
        mismatch = stems.symmetric_difference(files)
        if mismatch:
            raise ValueError(f"Unpaired files: {sorted(mismatch)[:5]}")
    return sorted(stems)


class FusionTrainDataset(Dataset):
    """Load aligned RGB, infrared, enhanced luminance and raw illumination crops."""

    def __init__(self, visible_dir, infrared_dir, enhanced_y_dir, illumination_dir):
        self.vi = index_images(visible_dir)
        self.ir = index_images(infrared_dir)
        self.enhanced = index_images(enhanced_y_dir)
        self.illumination = index_images(illumination_dir, (".npy",))
        self.stems = aligned_stems(self.vi, self.ir, self.enhanced, self.illumination)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, index):
        stem = self.stems[index]
        with Image.open(self.vi[stem]) as image:
            vi = to_tensor(image.convert("RGB"))
        with Image.open(self.ir[stem]) as image:
            ir = to_tensor(image.convert("L"))
        with Image.open(self.enhanced[stem]) as image:
            enhanced = to_tensor(image.convert("L"))
        raw = np.load(self.illumination[stem], allow_pickle=False)
        if raw.ndim != 2 or raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise ValueError(f"Expected a finite H x W float32 illumination map for {stem}")
        if not (vi.shape[-2:] == ir.shape[-2:] == enhanced.shape[-2:] == raw.shape):
            raise ValueError(f"Unaligned training data for {stem}")
        illumination = torch.from_numpy(raw).unsqueeze(0)
        return vi, ir, enhanced, illumination
