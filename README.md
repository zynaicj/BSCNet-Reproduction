# BSCNet reproduction

This repository contains the BSCNet implementation, the SegFormer-B0 controls, SUIM ablations, and comparison configurations for SUIM and DUT-USEG. The recorded validation measurements are in `results/`.

## Environment

Use Python 3.10 with PyTorch 2.1.2, torchvision 0.16.2, CUDA 11.8, MMCV 2.1.0, and MMEngine 0.10.7. The verified setup uses the local editable MMSegmentation package in this repository.

```powershell
python -m pip install -r requirements/paper1-windows.txt
python -m pip install -e .
python tools/bootstrap_checkpoints.py
```

Choose the MMCV wheel that matches the platform, Python, PyTorch and CUDA build. SAN additionally needs MMDetection 3.3.0 and pycocotools. The configuration sets the original training seeds separately for SUIM and DUT-USEG.

## Datasets

Download [SUIM](https://irvlab.cs.umn.edu/resources/suim-dataset) and [DUT-USEG](https://github.com/baxiyi/DUT-USEG) from the original providers. Populate `data/SUIM` and `data/USEG` with images under `JPEGImages/` and indexed label PNGs under `Segmentation/`. Keep the split lists supplied here. The paper protocols use 1,220 training and 305 validation images for SUIM, and 1,338 training and 149 validation images for DUT-USEG. The background class participates in evaluation.

```powershell
python tools/prepare_boundary_targets.py
```

## Released models

Download the model files from [GitHub Releases](https://github.com/zynaicj/BSCNet-Reproduction/releases) into the project directory. `weights.json` records the validation mIoU and SHA-256 digest for each file.

| Model | Configuration | Weight file |
|---|---|---|
| SegFormer-B0 on SUIM | `configs/local/baseline_suim_16val.py` | `SegFormer-B0-SUIM.pth` |
| BSCNet on SUIM | `configs/local/bscnet_suim_from_imagenet.py` | `BSCNet-SUIM.pth` |
| SegFormer-B0 on DUT-USEG | `configs/local/baseline_useg_16val.py` | `SegFormer-B0-DUT-USEG.pth` |
| BSCNet on DUT-USEG | `configs/local/bscnet_useg_from_imagenet_rerun01.py` | `BSCNet-DUT-USEG.pth` |

```powershell
python tools/test.py configs/local/bscnet_suim_from_imagenet.py BSCNet-SUIM.pth
python tools/test.py configs/local/bscnet_useg_from_imagenet_rerun01.py BSCNet-DUT-USEG.pth
```

To retrain a model, pass its configuration to `tools/train.py`. Local ablations and comparison configurations are under `configs/local/` and `configs/paper_comparisons/`.

The adapted UWSegFormer implementation is generated locally from the pinned upstream revision with `python tools/bootstrap_checkpoints.py --uwsegformer`. Its source reference is recorded under `third_party_sources/`.

## Attribution

This project extends [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) under its Apache 2.0 license. Changes for BSCNet include a boundary head and loss, training mask transforms, the SG-PCF decoder, the residual ASPP context module, and the SUIM and DUT-USEG dataset integrations. The UISS-Net adapter follows the upstream MIT license included with its source files.

## Reproducibility record

See [the environment, dataset and resolved configuration records](reproducibility/README.md).
