import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_first_spectrum(
    pt_file: str = "processed_nmr.pt",
    output_file: str = "spectrum_plot.png",
    ppm_max: float = 12.0,
) -> None:
    """Plot the first processed 1D 1H-NMR spectrum tensor in a low-stimulation dark grayscale theme."""
    data = torch.load(pt_file, map_location="cpu")
    spectrum = data["tensors"][0].squeeze().float().numpy()
    groups = data.get("groups", ["Alcohol", "Ketone", "Aromatic", "Amine", "Ether"])
    label_vec = data["labels"][0].numpy()
    active_groups = [name for name, flag in zip(groups, label_vec) if flag >= 0.5]
    groups_str = ", ".join(active_groups) if active_groups else "None"

    ppm_axis = np.linspace(0.0, ppm_max, spectrum.shape[0])

    bg_fig = "#121212"
    bg_ax = "#181818"
    fg_text = "#c8c8c8"
    fg_muted = "#8a8a8a"
    grid_col = "#2a2a2a"
    line_col = "#d4d4d4"

    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
    fig.patch.set_facecolor(bg_fig)
    ax.set_facecolor(bg_ax)

    ax.plot(ppm_axis, spectrum, color=line_col, linewidth=0.9)
    ax.fill_between(ppm_axis, spectrum, spectrum.min(), color=line_col, alpha=0.07)

    ax.set_title(
        f"Processed 1H-NMR 1D Spectrum Tensor (Sample 0 | Groups: {groups_str} | {spectrum.shape[0]} pts)",
        color=fg_text,
        fontsize=11,
        pad=10,
    )
    ax.set_xlabel("Chemical Shift (ppm)", color=fg_text, fontsize=9.5)
    ax.set_ylabel("Standardized Log-Intensity", color=fg_text, fontsize=9.5)

    ax.set_xlim(ppm_max, 0.0)
    ax.grid(True, color=grid_col, linestyle="--", linewidth=0.6, alpha=0.8)
    ax.tick_params(colors=fg_muted, labelsize=8.5)

    for spine_name, spine in ax.spines.items():
        if spine_name in ("top", "right"):
            spine.set_visible(False)
        else:
            spine.set_color(fg_muted)
            spine.set_linewidth(0.7)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, facecolor=bg_fig, edgecolor="none")
    plt.close(fig)
    print(f"Saved spectrum visualization to {output_file}")


if __name__ == "__main__":
    plot_first_spectrum()
