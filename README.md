---
title: Proton NMR Edge Inference
type: project
---

# 1D-CNN Proton NMR on Intel NCS2

A highly optimized 1D Convolutional Neural Network designed to classify benchtop proton nuclear magnetic resonance (1H-NMR) spectra locally on edge hardware.

This project trains a PyTorch model on 1D spectral arrays, exports the architecture to ONNX, and compiles it into an FP16 Intermediate Representation (.xml/.bin) using the OpenVINO 2022.3 Model Optimizer for zero-latency, offline inference on the Intel Neural Compute Stick 2 (Myriad X VPU).

## Architecture Stack

* **Training:** PyTorch
* **Data Ingestion:** `xml.etree` / `scipy` (parsing HMDB XML to continuous 1D tensors)
* **VPU Compiler:** OpenVINO 2022.3 LTS (`mo` ONNX -> IR FP16)
* **Hardware:** Intel NCS2 (16 SHAVE cores)

## Local Setup

Because Intel officially removed all support for the NCS2 (Myriad VPU) starting with their 2023 toolkits, this pipeline strictly relies on the legacy OpenVINO 2022.3 LTS release and requires a **Python 3.10** virtual environment.

```bash
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
