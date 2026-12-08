import time
import numpy as np
import pandas as pd
import streamlit as st
import torch
from openvino.runtime import Core

DEFAULT_GROUPS = ["Alkyl", "Allylic/Carbonyl", "Oxygenated", "Vinylic", "Aromatic", "Acidic"]
PPM_MAX = 12.0
CONFIDENCE_THRESHOLD = 0.5

st.set_page_config(
    page_title="Proton NMR Edge Inference",
    page_icon=":material/science:",
    layout="wide",
)


@st.cache_resource
def load_dataset(pt_path: str = "processed_nmr.pt"):
    data = torch.load(pt_path, map_location="cpu")
    groups = list(data.get("groups", DEFAULT_GROUPS))
    return data["tensors"], data["labels"], groups


@st.cache_resource
def load_compiled_model(xml_path: str = "nmr_vpu_model.xml"):
    core = Core()
    available = core.available_devices
    target_device = "MYRIAD" if "MYRIAD" in available else "CPU"
    model = core.read_model(model=xml_path)
    compiled_model = core.compile_model(model=model, device_name=target_device)
    output_layer = compiled_model.output(0)
    # Warm up device memory once on load
    dummy = np.zeros((1, 1, 4096), dtype=np.float32)
    _ = compiled_model([dummy])[output_layer]
    return compiled_model, output_layer, target_device, available


def run_inference(compiled_model, output_layer, tensor_1d: np.ndarray):
    input_data = np.expand_dims(tensor_1d[np.newaxis, :], axis=0)
    start = time.perf_counter()
    result = compiled_model([input_data])[output_layer]
    latency_ms = (time.perf_counter() - start) * 1000.0
    raw_logits = result[0]
    probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logits, -60.0, 60.0)))
    return raw_logits, probs, latency_ms


st.title("1H-NMR Edge Functional Group Classifier")
st.caption("Local OpenVINO inference dashboard for processed 4096-point 1H-NMR spectra.")

tensors, labels, groups = load_dataset()
compiled_model, output_layer, active_device, available_devices = load_compiled_model()

with st.sidebar:
    st.subheader("Spectrum selection")
    sample_idx = st.number_input(
        "Spectrum index",
        min_value=0,
        max_value=int(tensors.shape[0]) - 1,
        value=0,
        step=1,
    )
    st.divider()
    st.caption(f"Loaded spectra: {tensors.shape[0]:,}")
    st.caption(f"Active OpenVINO device: `{active_device}`")
    st.caption(f"Available devices: {', '.join(available_devices)}")

spectrum_np = tensors[int(sample_idx)].squeeze().float().numpy()
true_vec = labels[int(sample_idx)].numpy()
raw_logits, probs, latency_ms = run_inference(compiled_model, output_layer, spectrum_np)

detected = [(name, float(p)) for name, p in zip(groups, probs) if p >= CONFIDENCE_THRESHOLD]
undetected = [(name, float(p)) for name, p in zip(groups, probs) if p < CONFIDENCE_THRESHOLD]
ground_truth = [name for name, flag in zip(groups, true_vec) if flag >= CONFIDENCE_THRESHOLD]

col1, col2, col3 = st.columns(3)
col1.metric("Inference latency", f"{latency_ms:.2f} ms")
col2.metric("Detected groups", f"{len(detected)} / {len(groups)}")
col3.metric("OpenVINO target", active_device)

with st.container(border=True):
    st.subheader("Detected functional groups")
    with st.container(horizontal=True):
        if detected:
            for name, prob in detected:
                st.badge(
                    f"{name} ({prob:.1%})",
                    icon=":material/check_circle:",
                    color="green",
                )
        else:
            st.badge("No groups >= 50% confidence", icon=":material/remove_circle_outline:", color="gray")

        for name, prob in undetected:
            st.badge(f"{name} ({prob:.1%})", color="gray")

    st.caption(
        f"Ground truth labels: {', '.join(ground_truth) if ground_truth else 'None'}"
    )

with st.container(border=True):
    st.subheader("Processed 1D 1H-NMR spectrum")
    ppm_axis = np.linspace(0.0, PPM_MAX, spectrum_np.shape[0])
    chart_df = pd.DataFrame(
        {
            "Chemical Shift (ppm)": ppm_axis,
            "Normalized Intensity": spectrum_np,
        }
    )
    st.line_chart(
        chart_df,
        x="Chemical Shift (ppm)",
        y="Normalized Intensity",
        x_label="Chemical Shift (ppm)",
        y_label="Standardized Log-Intensity",
        color="#d4d4d4",
        width="stretch",
        alt="Processed 1H-NMR 1D spectrum tensor",
    )

with st.container(border=True):
    st.subheader("Model output scores")
    scores_df = pd.DataFrame(
        {
            "Functional Group": groups,
            "Raw Logit": np.round(raw_logits, 4),
            "Confidence": np.round(probs, 4),
            "Detected": [bool(p >= CONFIDENCE_THRESHOLD) for p in probs],
            "Ground Truth": [bool(f >= CONFIDENCE_THRESHOLD) for f in true_vec],
        }
    )
    st.dataframe(scores_df, width="stretch", hide_index=True)
