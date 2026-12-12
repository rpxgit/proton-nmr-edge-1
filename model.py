import torch
import torch.nn as nn
import torch.nn.functional as F


class NMRClassifier1D(nn.Module):
    """1D-CNN classifier structured for exact Intel NCS2 (Myriad X VPU) FP16 parity."""

    def __init__(self, num_classes=6):
        super(NMRClassifier1D, self).__init__()

        # Block 1: 4096 -> 2048 -> 1024 (Conv1 applied in 4 overlapping slices <= 1029 wide for Myriad X)
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=7, stride=2, padding=0)
        self.block1_tail = nn.Sequential(
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        # Block 2: 1024 -> 512 -> 256 (Myriad-safe MaxPool kernel_size=2)
        self.block2 = nn.Sequential(
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        # Block 3: 256 -> 128 -> 64 -> 32
        self.block3 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(512, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        # Pad (3, 3) and slice into 4 overlapping windows (width 1029 <= 2048) for identical stride-2 Conv1d
        xp = F.pad(x, (3, 3))
        x = torch.cat(
            [
                self.conv1(xp[:, :, 0:1029]),
                self.conv1(xp[:, :, 1024:2053]),
                self.conv1(xp[:, :, 2048:3077]),
                self.conv1(xp[:, :, 3072:4101]),
            ],
            dim=2,
        )
        x = self.block1_tail(x)
        x = self.block2(x)
        x = self.block3(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
