import time
import torch
import numpy as np
from openvino.runtime import Core

TARGET_GROUPS = ["Alkyl", "Allylic/Carbonyl", "Oxygenated", "Vinylic", "Aromatic", "Acidic"]


def run_edge_inference():
    # 1. Initialize OpenVINO and target the Myriad X VPU
    print("Initializing OpenVINO Core...")
    core = Core()

    print("Reading IR model and compiling for Intel NCS2 (MYRIAD)...")
    model = core.read_model(model="nmr_vpu_model.xml")
    compiled_model = core.compile_model(model=model, device_name="MYRIAD")

    # Get output tensor memory pointer
    output_layer = compiled_model.output(0)

    # 2. Grab a real spectrum from our pre-processed dataset
    print("Loading test spectrum from RAM...")
    data = torch.load("processed_nmr.pt", map_location="cpu")
    groups = data.get("groups", TARGET_GROUPS)

    # Extract the first tensor, cast to float32 NumPy array, and ensure [1, 1, 4096] shape
    test_tensor = data["tensors"][0].float().numpy()
    input_data = np.expand_dims(test_tensor, axis=0)
    true_label = data["labels"][0].numpy()

    # 3. Execute Inference on the Compute Stick
    print("Executing inference on the NCS2...")

    # Warm-up run (loads the weights into the VPU's CMX memory)
    _ = compiled_model([input_data])[output_layer]

    # Timed run
    start_time = time.perf_counter()
    result = compiled_model([input_data])[output_layer]
    latency = (time.perf_counter() - start_time) * 1000

    # 4. Parse Results (sigmoid + 0.5 confidence threshold)
    raw_logits = result[0]
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(raw_logits, -60.0, 60.0)))
    detected_bonds = [
        f"{name} ({prob:.2%})"
        for name, prob in zip(groups, probabilities)
        if prob >= 0.5
    ]
    true_groups = [
        name for name, flag in zip(groups, true_label) if flag >= 0.5
    ]

    print("\n--- NCS2 INFERENCE RESULTS ---")
    print(f"True Groups:     {true_groups if true_groups else ['None']}")
    print(f"Detected Bonds:  {detected_bonds if detected_bonds else ['None']}")
    print(f"Raw Logits:      {raw_logits}")
    print(f"Probabilities:   {np.round(probabilities, 4)}")
    print(f"VPU Latency:     {latency:.2f} ms")


if __name__ == "__main__":
    run_edge_inference()
