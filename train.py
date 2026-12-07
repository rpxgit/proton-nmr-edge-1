import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import NMRSpectraDataset
from model import NMRClassifier1D

def train_model(epochs=10, batch_size=16, learning_rate=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # 1. Load Dataset
    print("Loading pre-processed dataset from memory...")
    dataset = NMRSpectraDataset(pt_file="processed_nmr.pt")
    
    if len(dataset) == 0:
        print("Error: No data found in processed_nmr.pt.")
        return

    # 2. Train/Test Split (80% Train, 20% Test)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    
    print(f"Total spectra: {len(dataset)} | Training on: {train_size} | Testing on: {test_size}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 3. Initialize Model
    model = NMRClassifier1D(num_classes=5).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 4. Training and Evaluation Loop
    for epoch in range(epochs):
        # --- TRAINING PHASE ---
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device).float()
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        train_loss = running_loss / len(train_loader)

        # --- TESTING PHASE ---
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device).float()
                outputs = model(inputs)
                predicted = (torch.sigmoid(outputs) >= 0.5).float()
                total += labels.numel()
                correct += (predicted == labels).sum().item()
                
        test_acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.4f} | Unseen Test Accuracy: {test_acc:.2f}%")

    # 5. Save Weights for OpenVINO Export
    torch.save(model.state_dict(), "nmr_model_weights.pth")
    print("Training complete. Weights saved to nmr_model_weights.pth")

if __name__ == "__main__":
    train_model()
