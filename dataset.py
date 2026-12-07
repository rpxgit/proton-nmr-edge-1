import os
import glob
import torch
import numpy as np
import xml.etree.ElementTree as ET
from scipy.ndimage import gaussian_filter1d
from torch.utils.data import Dataset

# dataset.py
class NMRSpectraDataset(Dataset):
    def __init__(self, pt_file="processed_nmr.pt"):
        # Load the preprocessed dict directly into memory
        data = torch.load(pt_file)
        self.tensors = data['tensors']
        self.labels = data['labels']

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Cast the float16 tensor back to float32 on the fly for the PyTorch model
        return self.tensors[idx].float(), self.labels[idx]