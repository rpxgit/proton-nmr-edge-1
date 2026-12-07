# preprocess.py
import os
import glob
import torch
import numpy as np
import xml.etree.ElementTree as ET
from scipy.ndimage import gaussian_filter1d

TARGET_GROUPS = ["Alcohol", "Ketone", "Aromatic", "Amine", "Ether"]

# Diagnostic 1H-NMR chemical shift regions (ppm) for each target functional group
FUNCTIONAL_GROUP_RANGES = [
    (4.0, 5.5),  # Alcohol (-OH / CH-OH)
    (2.0, 2.6),  # Ketone (alpha-CH next to C=O)
    (6.5, 8.5),  # Aromatic (Ar-H)
    (2.6, 3.3),  # Amine (CH-N / N-H)
    (3.3, 4.0),  # Ether (R-O-CH)
]


def assign_functional_group_labels(c_shifts):
    """Assign a 5-element multi-hot binary vector for TARGET_GROUPS from peak shifts."""
    multi_hot = [0.0] * len(TARGET_GROUPS)
    for shift in c_shifts:
        for group_idx, (low_ppm, high_ppm) in enumerate(FUNCTIONAL_GROUP_RANGES):
            if low_ppm <= shift < high_ppm or (group_idx == 2 and shift == high_ppm):
                multi_hot[group_idx] = 1.0
    return multi_hot


def preprocess_dataset(data_dir="data", output_file="processed_nmr.pt", sequence_length=4096, ppm_max=12.0):
    filepaths = glob.glob(os.path.join(data_dir, "*.xml"))
    print(f"Found {len(filepaths)} XML files. Starting processing...")

    all_tensors = []
    all_labels = []

    for idx, filepath in enumerate(filepaths):
        if idx % 1000 == 0:
            print(f"Processed {idx}/{len(filepaths)} files...")

        spectrum = np.zeros(sequence_length, dtype=np.float32)
        c_shifts = []

        try:
            tree = ET.parse(filepath)
            root = tree.getroot()

            peaks = list(root.iter('nmr-one-d-peak')) or list(root.iter('nmr-peak'))
            for peak in peaks:
                c_shift_elem = peak.find('chemical-shift')
                if c_shift_elem is None:
                    c_shift_elem = peak.find('c-shift')
                intensity_elem = peak.find('intensity')

                if (
                    c_shift_elem is not None
                    and c_shift_elem.text
                    and intensity_elem is not None
                    and intensity_elem.text
                ):
                    try:
                        c_shift = float(c_shift_elem.text)
                        intensity = float(intensity_elem.text)

                        if 0 <= c_shift <= ppm_max:
                            index = int((c_shift / ppm_max) * (sequence_length - 1))
                            spectrum[index] += intensity
                            c_shifts.append(c_shift)
                    except ValueError:
                        continue
        except Exception:
            continue

        # Mathematical smoothing and normalization
        spectrum = gaussian_filter1d(spectrum, sigma=2.0)
        spectrum = np.log1p(np.abs(spectrum))
        std_val = np.std(spectrum)
        if std_val > 0:
            spectrum = (spectrum - np.mean(spectrum)) / std_val

        # Assign 5-element multi-hot functional group label
        label = assign_functional_group_labels(c_shifts)

        all_tensors.append(torch.tensor(spectrum, dtype=torch.float16).unsqueeze(0))
        all_labels.append(label)

    if not all_tensors:
        print("No valid data processed. Check the XML files.")
        return

    stacked_tensors = torch.stack(all_tensors)
    stacked_labels = torch.tensor(all_labels, dtype=torch.float32)

    torch.save(
        {
            'tensors': stacked_tensors,
            'labels': stacked_labels,
            'groups': TARGET_GROUPS,
        },
        output_file,
    )
    print(f"Saved {len(all_tensors)} records to {output_file} with {len(TARGET_GROUPS)}-class multi-hot labels.")


if __name__ == "__main__":
    preprocess_dataset()
