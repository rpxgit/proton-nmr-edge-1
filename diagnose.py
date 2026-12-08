import numpy as np
import torch
from openvino.runtime import Core
from dataset import NMRSpectraDataset
from model import NMRClassifier1D

DEFAULT_GROUPS = ["Alkyl", "Allylic/Carbonyl", "Oxygenated", "Vinylic", "Aromatic", "Acidic"]


def main():
    data = torch.load("processed_nmr.pt", map_location="cpu")
    labels = data["labels"]
    groups = list(data.get("groups", DEFAULT_GROUPS))
    total_samples = labels.shape[0]
    num_classes = labels.shape[1]

    print(f"=== Class Balance ({total_samples} spectra) ===")
    pos_counts = (labels >= 0.5).sum(dim=0).tolist()
    for name, count in zip(groups, pos_counts):
        pct = 100.0 * count / total_samples if total_samples > 0 else 0.0
        print(f"  {name:<18s}: {int(count):6d} / {total_samples} ({pct:6.2f}%)")

    # Load sample index 0 using the exact same preprocessing as dataset.py
    dataset = NMRSpectraDataset(pt_file="processed_nmr.pt")
    sample_tensor, sample_label = dataset[0]
    input_torch = sample_tensor.unsqueeze(0)  # [1, 1, 4096]
    input_np = input_torch.numpy()

    print(f"\n=== Sample 0 Inference Comparison ===")
    print(f"Sample 0 True Labels: {sample_label.numpy().tolist()}")

    # 1. PyTorch CPU
    pt_model = NMRClassifier1D(num_classes=num_classes)
    pt_model.load_state_dict(torch.load("nmr_model_weights.pth", map_location="cpu"))
    pt_model.eval()
    with torch.no_grad():
        pt_logits = pt_model(input_torch).numpy()[0]

    # 2. OpenVINO CPU & 3. OpenVINO MYRIAD
    core = Core()
    ir_model = core.read_model(model="nmr_vpu_model.xml")

    cpu_compiled = core.compile_model(model=ir_model, device_name="CPU")
    ov_cpu_logits = cpu_compiled([input_np])[cpu_compiled.output(0)][0]

    if "MYRIAD" in core.available_devices:
        myriad_compiled = core.compile_model(model=ir_model, device_name="MYRIAD")
        ov_myriad_logits = myriad_compiled([input_np])[myriad_compiled.output(0)][0]
    else:
        ov_myriad_logits = None

    print("\nLogits side by side:")
    print(f"  {'Class':<18s} | {'PyTorch CPU':>12s} | {'OpenVINO CPU':>12s} | {'OpenVINO MYRIAD':>15s}")
    print("  " + "-" * 66)
    for idx, name in enumerate(groups):
        myriad_str = f"{ov_myriad_logits[idx]:15.6f}" if ov_myriad_logits is not None else f"{'N/A':>15s}"
        print(f"  {name:<18s} | {pt_logits[idx]:12.6f} | {ov_cpu_logits[idx]:12.6f} | {myriad_str}")

    if ov_myriad_logits is not None:
        max_diff_cpu = float(np.max(np.abs(pt_logits - ov_cpu_logits)))
        max_diff_vpu = float(np.max(np.abs(pt_logits - ov_myriad_logits)))
        print(f"\nMax |PyTorch - OpenVINO CPU|:    {max_diff_cpu:.6f}")
        print(f"Max |PyTorch - OpenVINO MYRIAD|: {max_diff_vpu:.6f}")
    else:
        print("\nMYRIAD device not available in core.available_devices:", core.available_devices)


if __name__ == "__main__":
    main()
