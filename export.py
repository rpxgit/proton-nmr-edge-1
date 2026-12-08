import inspect
import subprocess
import torch
from model import NMRClassifier1D


def export_to_openvino():
    # 1. Load the trained PyTorch model
    print("Loading PyTorch model...")
    model = NMRClassifier1D(num_classes=6)
    model.load_state_dict(torch.load("nmr_model_weights.pth", map_location="cpu"))
    model.eval()

    # 2. Export to ONNX (Strictly static shapes, opset 13, constant folding)
    print("Exporting to ONNX format...")
    dummy_input = torch.randn(1, 1, 4096)
    onnx_path = "nmr_model.onnx"

    export_kwargs = {
        "export_params": True,
        "opset_version": 13,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy_input, onnx_path, **export_kwargs)
    print(f"ONNX model saved to {onnx_path}")

    # 3. Compile to OpenVINO FP16 using Model Optimizer (mo)
    print("Compiling for Intel NCS2 (FP16)...")
    mo_command = [
        "mo",
        "--input_model", onnx_path,
        "--data_type", "FP16",
        "--input_shape", "[1,1,4096]",  # Hardcode the input shape for the VPU compiler
        "--output_dir", ".",
        "--model_name", "nmr_vpu_model",
    ]

    subprocess.run(mo_command, check=True)
    print("Compilation complete. Ready for the NCS2.")


if __name__ == "__main__":
    export_to_openvino()
