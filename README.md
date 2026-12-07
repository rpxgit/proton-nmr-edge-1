# 1D-CNN Proton NMR on Intel NCS2

A lightweight 1D Convolutional Neural Network pipeline that classifies proton nuclear magnetic resonance ($^1\text{H}$-NMR) spectra locally on edge hardware using the **Intel Neural Compute Stick 2 (Myriad X VPU)**.

## Processed Spectrum Tensor

![Processed 1H-NMR 1D Spectrum Tensor](spectrum_plot.png)

## 4-Step Pipeline Architecture

### 1. Data Ingestion (`preprocess.py`)
* Scans raw HMDB XML spectrum files in `data/` (`*.xml`).
* Parses `<nmr-peak>` entries (`<c-shift>` and `<intensity>`) within `0`–`12 ppm` and bins intensities onto a continuous **4096-point** 1D array.
* Applies Gaussian broadening (`scipy.ndimage.gaussian_filter1d`, `sigma=2.0`) to transform discrete peak lists into smooth spectral envelopes.
* Applies `np.log1p` dynamic-range compression and zero-mean / unit-variance standardization, then casts tensors to `float16` and packs them into `processed_nmr.pt` to keep RAM usage low during dataset preparation.

### 2. PyTorch Training (`dataset.py`, `model.py`, `train.py`)
* **`NMRSpectraDataset`** (`dataset.py`) loads `processed_nmr.pt` and casts each `float16` tensor to `float32` on the fly in `__getitem__`.
* **`NMRClassifier1D`** (`model.py`) is a 3-block 1D-CNN (`Conv1d` + `BatchNorm1d` + `ReLU` + `MaxPool1d`) ending in a **fixed static `AvgPool1d(kernel_size=256)`** (replacing dynamic `AdaptiveAvgPool1d` for VPU compatibility) followed by a `Dropout(0.3)` and 2-layer MLP head (`64 -> 32 -> 2`).
* **`train.py`** trains the classifier with `CrossEntropyLoss` and `Adam` (`epochs=10`, `batch_size=16`, `lr=0.001`) and saves weights to `nmr_model_weights.pth`.

### 3. OpenVINO Export (`export.py`)
* Loads `nmr_model_weights.pth` in evaluation mode and exports to `nmr_model.onnx` with a **strictly static input shape `[1, 1, 4096]`** (omitting `dynamic_axes` to avoid OpenVINO `Reshape` graph collapse).
* Invokes the OpenVINO Model Optimizer (`mo`) to compile the ONNX graph with `--data_type FP16` and `--input_shape [1,1,4096]` into OpenVINO Intermediate Representation files (`nmr_vpu_model.xml` and `nmr_vpu_model.bin`).

### 4. Edge Inference (`inference.py`)
* Initializes `openvino.runtime.Core()`, loads `nmr_vpu_model.xml`, and compiles the network onto `device_name="MYRIAD"` (Intel NCS2).
* Extracts a sample spectrum from `processed_nmr.pt` (`[1, 1, 4096]`, `float32`), runs a warm-up inference pass to populate VPU CMX memory, and times inference latency (`~3.00 ms` on Myriad X) along with predicted class and raw logits.

## Local Setup & Execution

Because Intel removed NCS2 (`MYRIAD`) support starting in OpenVINO 2023, this pipeline uses **Python 3.10** and **OpenVINO 2022.3.1**. On Windows, the PyPI `openvino` wheel omits `openvino_intel_myriad_plugin.dll`, so install the OpenVINO 2022.3.1 runtime archive and initialize `setupvars.bat` before running VPU inference.

```powershell
# 1. Create and activate Python 3.10 virtual environment
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Run the pipeline
python preprocess.py
python train.py
python export.py
python visualize.py

# 3. Run edge inference on Intel NCS2 (with OpenVINO 2022.3.1 runtime initialized)
cmd.exe /c "call C:\intel\openvino_2022.3.1\setupvars.bat && .\.venv\Scripts\python.exe inference.py"
```
