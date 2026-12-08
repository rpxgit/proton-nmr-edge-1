import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import NMRSpectraDataset
from model import NMRClassifier1D

CLASS_NAMES = ["Alkyl", "Allylic/Carbonyl", "Oxygenated", "Vinylic", "Aromatic", "Acidic"]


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

    # Compute dynamic pos_weight = clamp(num_neg / max(num_pos, 1), 1.0, 20.0) on train split
    train_labels = dataset.labels[train_dataset.indices].float()
    num_pos = (train_labels >= 0.5).sum(dim=0).float()
    num_neg = train_labels.shape[0] - num_pos
    pos_weight = (num_neg / torch.clamp(num_pos, min=1.0)).clamp(min=1.0, max=20.0).to(device)
    print(f"Dynamic pos_weight: {[round(float(w), 2) for w in pos_weight.cpu()]}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 3. Initialize Model
    num_classes = train_labels.shape[1]
    model = NMRClassifier1D(num_classes=num_classes).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 4. Training and Evaluation Loop
    for epoch in range(epochs):
        # --- TRAINING PHASE ---
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).float()
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)

        # --- TESTING PHASE ---
        model.eval()
        tp = torch.zeros(num_classes, dtype=torch.float64)
        fp = torch.zeros(num_classes, dtype=torch.float64)
        fn = torch.zeros(num_classes, dtype=torch.float64)

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                labels = labels.to(device).float()
                outputs = model(inputs)
                preds = (torch.sigmoid(outputs) >= 0.5).float()

                tp += (preds * labels).sum(dim=0).cpu().double()
                fp += (preds * (1.0 - labels)).sum(dim=0).cpu().double()
                fn += ((1.0 - preds) * labels).sum(dim=0).cpu().double()

        precision = tp / torch.clamp(tp + fp, min=1e-9)
        recall = tp / torch.clamp(tp + fn, min=1e-9)
        f1 = 2.0 * precision * recall / torch.clamp(precision + recall, min=1e-9)
        macro_f1 = float(f1.mean().item())

        print(f"\nEpoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.4f} | Macro-F1: {macro_f1:.4f}")
        for idx in range(num_classes):
            name = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"Class {idx}"
            print(
                f"  {name:<18s} | P: {precision[idx]:.4f} | R: {recall[idx]:.4f} | F1: {f1[idx]:.4f}"
            )

    # 5. Save Weights for OpenVINO Export
    torch.save(model.state_dict(), "nmr_model_weights.pth")
    print("\nTraining complete. Weights saved to nmr_model_weights.pth")


if __name__ == "__main__":
    train_model()
