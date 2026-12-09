# Reproduce the BSCNet experiments

`runtime.json` records the measured Windows `paper1` environment, including the Python, GPU driver, CUDA runtime, cuDNN and package versions. `requirements-paper1.txt` is the version lock with platform-independent download locations. The MMCV wheel must match the platform, Python, PyTorch and CUDA build. Install this repository's editable MMSegmentation package, so the BSCNet modules and dataset classes are registered.

```powershell
conda create -n paper1 python=3.10.22 -y
conda activate paper1
python -m pip install -r reproducibility/requirements-paper1.txt
python -m pip install -e . --no-deps
```

## Data and models

`datasets.json` records the exact split files and their SHA-256 hashes, class order and evaluation labels. Use the listed splits with the original indexed PNG annotations. Run the boundary-target generator after organizing the two datasets.

```powershell
python tools/prepare_boundary_targets.py
python tools/bootstrap_checkpoints.py
```

The pretrained-backbone downloads and their hashes are in `checkpoint_sources.json`. The public model Release provides the selected SUIM and DUT-USEG `state_dict` files. `weights.json` in that Release provides the download hashes.

```powershell
python tools/test.py configs/local/bscnet_suim_from_imagenet.py BSCNet-SUIM.pth
python tools/test.py configs/local/bscnet_useg_from_imagenet_rerun01.py BSCNet-DUT-USEG.pth
```

## Training and evaluation configuration

`experiments.json` indexes all executable configurations and their fully resolved equivalents in `resolved_configs/`. The resolved copies preserve configuration inheritance, the data pipeline, the optimizer and schedule, augmentation, validation settings and random seed. SUIM uses seed `1928516841` and DUT-USEG uses seed `1238453581`. The original runs use `deterministic=False`.

Run the desired configuration through the standard entry point, for example:

```powershell
python tools/train.py configs/local/bscnet_useg_from_imagenet_rerun01.py
```

The UWSegFormer configurations use the separately prepared upstream adaptation. See the source references and setup procedure in the public repository README.
