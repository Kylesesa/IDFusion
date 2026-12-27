# IDFusion

Official PyTorch code for [*IDFusion: Illumination-guided dual-branch learning for infrared and visible image fusion*](https://doi.org/10.1016/j.patcog.2026.115347).

> 📝 **Published in** *Pattern Recognition* (PR), Vol. 185, 2027, Article 115347<br>
> 🧑‍💻 **Authors** [Kaicheng Xu](https://github.com/Kylesesa), Peng Liu, Congxuan Zhang, An Wei, Zhen Chen, Ke Lu, Weiming Hu

<p align="center">
  <a href="#environment">Setup</a> &middot;
  <a href="#datasets">Datasets</a> &middot;
  <a href="#train">Train</a> &middot;
  <a href="#test">Test</a> &middot;
  <a href="#citation">Citation</a>
</p>

## Overview

<p align="center">
  <a href="figures/framework.png">
    <img src="figures/framework.png" width="94%" alt="IDFusion training and inference paths. A frozen low-light enhancement model provides supervision for the fusion network.">
  </a>
</p>
<p align="center">
  <strong>Fig. 1.</strong> Overall framework of IDFusion. Red arrows indicate training supervision.
</p>

<p align="center">
  <a href="figures/fusionworkflow.png">
    <img src="figures/fusionworkflow.png" width="94%" alt="Dual-branch fusion network with shifted-window attention, detail-enhanced convolutions, feature aggregation and reconstruction.">
  </a>
</p>
<p align="center">
  <strong>Fig. 2.</strong> Dual-branch fusion network for global structure (LFPB) and fine details (HFPB).
</p>

## Environment

We ran the experiments on a single NVIDIA A100 (40 GB).

| Python | PyTorch | torchvision | NumPy | Pillow |
| --- | --- | --- | --- | --- |
| 3.7.16 | 1.11.0 | 0.12.0 | 1.21.5 | 9.4.0 |

```bash
conda create -n idfusion python=3.7.16 -y
conda activate idfusion
python -m pip install -r requirements.txt
```

## Datasets

For testing, place aligned visible and infrared images in `data/vi/` and `data/ir/`. Each pair must have the same filename stem and dimensions.

```text
IDFusion/
├── checkpoints/
│   └── IDFusion.pth        # Pretrained weights (included)
├── data/                   # Test pairs
│   ├── vi/001.png          # Visible image
│   └── ir/001.png          # Infrared image
└── train/                  # Training only
    ├── vi/crop_001.png
    ├── ir/crop_001.png
    ├── Y_en/crop_001.png   # Enhanced visible luminance
    └── L/crop_001.npy      # Raw illumination map
```

## Train

To save training time, we run the frozen Diff-Retinex model offline and cache the enhanced visible luminance (`Y_en`) and raw illumination maps (`L`). Both are used only for training supervision.

Prepare aligned 224 × 224 sliding-window crops with matching filename stems across the four training folders. Save each illumination crop as a 2D `float32` NumPy array.

```bash
python train.py
```

The training script saves a checkpoint in `outputs/` after each epoch.

## Test

Inference requires only the original image pairs and the included [pretrained weights](checkpoints/IDFusion.pth). The script uses CUDA when available and falls back to CPU.

```bash
python inference.py --vi-dir data/vi --ir-dir data/ir --output-dir results
```

Fused images are saved in `results/` under the visible image filenames. Keep the original filenames for benchmark runs because the default mode seeds stochastic depth by filename.

## Citation

```bibtex
@article{xu2027idfusion,
  author  = {Xu, Kaicheng and Liu, Peng and Zhang, Congxuan and Wei, An
             and Chen, Zhen and Lu, Ke and Hu, Weiming},
  title   = {{IDFusion}: Illumination-guided dual-branch learning
             for infrared and visible image fusion},
  journal = {Pattern Recognition},
  volume  = {185},
  pages   = {115347},
  year    = {2027},
  doi     = {10.1016/j.patcog.2026.115347}
}
```

K. Xu et al., “IDFusion: Illumination-guided dual-branch learning for infrared and visible image fusion,” *Pattern Recognition*, vol. 185, Art. no. 115347, 2027. [doi:10.1016/j.patcog.2026.115347](https://doi.org/10.1016/j.patcog.2026.115347).
