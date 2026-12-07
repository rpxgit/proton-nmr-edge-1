import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import NMRSpectraDataset
from model import NMRClassifier1D

def train_model(epochs=10, batch_size=16, learning_rate=0.001):
    # Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Load Dataset directly from the preprocessed .pt file
    print("Loading pre-processed dataset from memory...")
    dataset = NMRSpectraDataset(pt_file="processed_nmr.pt")
    
    if len(dataset) == 0:
        print("Error: No data found in processed_nmr.pt.")
        return

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize Model, Loss, and Optimizer
    model = NMRClassifier1D(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training Loop
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)

            # Forward pass
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

            # Track metrics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.2f}%")

    # Save the PyTorch weights
    torch.save(model.state_dict(), "nmr_model_weights.pth")
    print("Training complete. Weights saved to nmr_model_weights.pth")

if __name__ == "__main__":
    train_model()