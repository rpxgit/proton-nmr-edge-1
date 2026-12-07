# preprocess.py
import os
import glob
import torch
import numpy as np
import xml.etree.ElementTree as ET
from scipy.ndimage import gaussian_filter1d

def preprocess_dataset(data_dir="data", output_file="processed_nmr.pt", sequence_length=4096, ppm_max=12.0):
    filepaths = glob.glob(os.path.join(data_dir, "*.xml"))
    print(f"Found {len(filepaths)} XML files. Starting processing...")
    
    all_tensors = []
    all_labels = []

    for idx, filepath in enumerate(filepaths):
        if idx % 1000 == 0:
            print(f"Processed {idx}/{len(filepaths)} files...")
            
        spectrum = np.zeros(sequence_length, dtype=np.float32)
        
        try:
            tree = ET.parse(filepath)
            root = tree.getroot()
            
            for peak in root.iter('nmr-peak'):
                c_shift_elem = peak.find('c-shift')
                intensity_elem = peak.find('intensity')
                
                if c_shift_elem is not None and intensity_elem is not None:
                    try:
                        c_shift = float(c_shift_elem.text)
                        intensity = float(intensity_elem.text)
                        
                        if 0 <= c_shift <= ppm_max:
                            index = int((c_shift / ppm_max) * (sequence_length - 1))
                            spectrum[index] += intensity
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

        # Cast to float16 to halve RAM footprint for the 16GB i7
        label = 1 if "metabolite" in os.path.basename(filepath).lower() else 0
        
        all_tensors.append(torch.tensor(spectrum, dtype=torch.float16).unsqueeze(0))
        all_labels.append(label)

    if not all_tensors:
        print("No valid data processed. Check the XML files.")
        return

    stacked_tensors = torch.stack(all_tensors)
    stacked_labels = torch.tensor(all_labels, dtype=torch.long)
    
    torch.save({'tensors': stacked_tensors, 'labels': stacked_labels}, output_file)
    print(f"Saved {len(all_tensors)} records to {output_file}.")

if __name__ == "__main__":
    preprocess_dataset()