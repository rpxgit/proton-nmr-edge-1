# preprocess.py
import os
import glob
import torch
import numpy as np
import xml.etree.ElementTree as ET
from scipy.ndimage import gaussian_filter1d

TARGET_GROUPS = ["Alkyl", "Allylic/Carbonyl", "Oxygenated", "Vinylic", "Aromatic", "Acidic"]


def preprocess_dataset(data_dir="data", output_file="processed_nmr.pt", sequence_length=4096, ppm_max=12.0):
    filepaths = glob.glob(os.path.join(data_dir, "*.xml"))
    print(f"Found {len(filepaths)} XML files. Starting processing...")

    all_tensors = []
    all_labels = []

    for idx, filepath in enumerate(filepaths):
        if idx % 1000 == 0:
            print(f"Processed {idx}/{len(filepaths)} files...")

        spectrum = np.zeros(sequence_length, dtype=np.float32)

        # --- DETERMINISTIC SPECTRAL COMPOSITION LABELER ---
        # Bins: [Alkyl, Allylic/Carbonyl, Oxygenated, Vinylic, Aromatic, Acidic]
        bin_intensities = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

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

                        # Accumulate intensity into the physics-based bins
                        if 0.0 <= c_shift < 1.5:
                            bin_intensities[0] += intensity
                        elif 1.5 <= c_shift < 3.0:
                            bin_intensities[1] += intensity
                        elif 3.0 <= c_shift < 4.5:
                            bin_intensities[2] += intensity
                        elif 4.5 <= c_shift < 6.5:
                            bin_intensities[3] += intensity
                        elif 6.5 <= c_shift < 9.0:
                            bin_intensities[4] += intensity
                        elif 9.0 <= c_shift <= 12.0:
                            bin_intensities[5] += intensity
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

        # Scale-invariant relative integral threshold (>= 2% of total spectral signal)
        total_intensity = sum(bin_intensities)
        if total_intensity > 0:
            label_array = [
                1.0 if (val / total_intensity) >= 0.02 else 0.0
                for val in bin_intensities
            ]
        else:
            label_array = [0.0] * len(bin_intensities)

        # The new label is a mathematically derived composition vector
        label = torch.tensor(label_array, dtype=torch.float32)
        # --------------------------------------------------

        all_tensors.append(torch.tensor(spectrum, dtype=torch.float16).unsqueeze(0))
        all_labels.append(label)

    if not all_tensors:
        print("No valid data processed. Check the XML files.")
        return

    stacked_tensors = torch.stack(all_tensors)
    stacked_labels = torch.stack(all_labels)

    torch.save(
        {
            'tensors': stacked_tensors,
            'labels': stacked_labels,
            'groups': TARGET_GROUPS,
        },
        output_file,
    )
    print(f"Saved {len(all_tensors)} records to {output_file} with {len(TARGET_GROUPS)}-class composition labels.")


if __name__ == "__main__":
    preprocess_dataset()
