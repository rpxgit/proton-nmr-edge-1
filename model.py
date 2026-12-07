import torch
import torch.nn as nn

class NMRClassifier1D(nn.Module):
    def __init__(self, num_classes=2):
        super(NMRClassifier1D, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1: 4096 -> 2048 -> 1024
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            
            # Block 2: 1024 -> 512 -> 256
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            
            # Block 3: 256 -> 256
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            
            # Replaced dynamic AdaptiveAvgPool1d with fixed static pooling
            nn.AvgPool1d(kernel_size=256) 
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x