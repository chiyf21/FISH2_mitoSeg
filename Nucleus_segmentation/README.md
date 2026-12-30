# FISH2 nucleus segmentation

This standalone pipeline segments nuclear foreground from native FISH2 grayscale EM. A six-level 2D U-Net operates at 16 nm per pixel. Optional 3D cleanup selects the target nucleus in a single-cell region. The network weights are independent of the mitochondrial models in the rest of this repository.

## Setup

From the repository root, install Git LFS and use a Python environment with NumPy, SciPy and PyTorch (tested with Python 3.12 and PyTorch 2.6).

```bash
git lfs pull --include="Nucleus_segmentation/weights/*.pt"
(cd Nucleus_segmentation/weights && sha256sum -c SHA256SUMS)
python -m pip install numpy scipy "torch>=2.4"
python -m unittest discover -s Nucleus_segmentation
```

[unet.py](unet.py) defines the model. [weights/unet_v5_raw.pt](weights/unet_v5_raw.pt) is the tensor-only state dictionary of the selected V5 raw-intensity checkpoint (epoch 36). It includes batch normalization buffers. Load with `weights_only=True` and strict key checking. Training state, evaluation records and data are omitted.

## Predict

```bash
python Nucleus_segmentation/inference.py em.npy foreground.npy --device cpu
python Nucleus_segmentation/inference.py em.npy nucleus.npy --cell cell.npy --device cuda
```

- Use uint8 EM in YX or ZYX order, 8 nm XY. Output is a boolean NumPy array on the input grid. Choose a new output filename each time.
- Without a cell mask, inference returns all predicted nuclear foreground, independently per plane. Separate touching nuclei before using such a mask for single-nucleus measurements.
- For a single nucleus, supply a binary target-cell mask aligned to the ZYX input (30 nm Z, at least seven planes). Include surrounding tissue and the complete nucleus where possible. [postprocess.py](postprocess.py) screens damaged planes, selects components by cell overlap, interpolates gaps, retains a connected 3D target and fills holes. The cell boundary does not hard-clip the result. An empty output indicates that no target was retained.
- [inference.py](inference.py) averages 2 x 2 pixels, scales by 255, and blends 512 x 512 sigmoid probability tiles with a stride of 256 and a separable Hann window (1D floor 0.05). It upsamples bilinearly and thresholds at 0.5. Odd edges are replicated before averaging. Small inputs use reflected padding. CUDA uses BF16 when supported. CPU uses FP32. Reduce `--batch-size` to lower memory use.
- Inspect masks and exclude incomplete or unreliable nuclei before sampling surfaces. The [nuclear representation workflow](https://github.com/chiyf21/FISH2_mitoRepresent/tree/main/Nucleus_representation) describes the additional inputs required for embedding extraction.
