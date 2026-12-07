import os
import glob
import torch
import numpy as np
import xml.etree.ElementTree as ET
from scipy.ndimage import gaussian_filter1d
from torch.utils.data import Dataset

class NMRSpectraDataset(Dataset):
    def __init__(self, data_dir, sequence_length=4096, ppm_max=12.0):
        """
        Parses HMDB NMR XML files and bins them into a continuous 1D tensor.
        ppm_max: The maximum parts-per-million (chemical shift) to map.
        sequence_length: The fixed array length required by the VPU.
        """
        self.filepaths = glob.glob(os.path.join(data_dir, "*.xml"))
        self.sequence_length = sequence_length
        self.ppm_max = ppm_max
        self.labels = self._extract_labels()

    def _extract_labels(self):
        # Placeholder: Classify based on an arbitrary rule for the demo (e.g., file size or name)
        # In a real scenario, you would parse the <metabolite> disease metadata
        return [1 if "metabolite" in os.path.basename(f).lower() else 0 for f in self.filepaths]

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        # Create an empty continuous spectrum
        spectrum = np.zeros(self.sequence_length, dtype=np.float32)
        
        try:
            # Parse the HMDB XML
            tree = ET.parse(self.filepaths[idx])
            root = tree.getroot()
            
            # HMDB XMLs list peaks under <nmr-peaks> -> <nmr-peak>
            for peak in root.iter('nmr-peak'):
                c_shift_elem = peak.find('c-shift')
                intensity_elem = peak.find('intensity')
                
                if c_shift_elem is not None and intensity_elem is not None:
                    try:
                        c_shift = float(c_shift_elem.text)
                        intensity = float(intensity_elem.text)
                        
                        # Map the chemical shift (ppm) to the 4096-point array index
                        if 0 <= c_shift <= self.ppm_max:
                            index = int((c_shift / self.ppm_max) * (self.sequence_length - 1))
                            spectrum[index] += intensity
                    except ValueError:
                        continue
        except Exception as e:
            print(f"Error parsing {self.filepaths[idx]}: {e}")

        # Apply line broadening to simulate a real continuous benchtop NMR spectrum
        spectrum = gaussian_filter1d(spectrum, sigma=2.0)

        # Normalize the spectrum for FP16 precision
        spectrum = np.log1p(np.abs(spectrum))
        std_val = np.std(spectrum)
        if std_val > 0:
            spectrum = (spectrum - np.mean(spectrum)) / std_val

        # Reshape to [Channel, Length] for PyTorch Conv1D
        tensor_data = torch.tensor(spectrum).unsqueeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return tensor_data, label