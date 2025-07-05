import utils.session
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Configuration
TRAIN_FEATURES_FILE = '/content/features/train_features.npy'
TRAIN_LABELS_FILE = '/content/features/train_labels.npy'
TEST_FEATURES_FILE = '/content/features/test_features.npy'
TEST_LABELS_FILE = '/content/features/test_labels.npy'
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Custom Dataset for classifier training
class ComedyDataset(Dataset):
    def __init__(self, features_file, labels_file):
        self.features = np.load(features_file, allow_pickle=True)
        self.labels = np.load(labels_file, allow_pickle=True)
        valid_idx = self.labels != -1
        self.features = self.features[valid_idx]
        self.labels = self.labels[valid_idx]
        self.features = torch.tensor(self.features, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# MLP Classifier
class ComedyClassifier(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Train classifier
def train_classifier():
    dataset = ComedyDataset(TRAIN_FEATURES_FILE, TRAIN_LABELS_FILE)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    model = ComedyClassifier().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for features, labels in train_loader:
            features, labels = features.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_preds = []
        val_labels = []
        val_loss = 0.0
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(DEVICE), labels.to(DEVICE)
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds)
        print(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {train_loss/len(train_loader):.4f}, "
              f"Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), '/content/features/best_classifier.pth')

# Evaluate on test set
def evaluate_test_set():
    model = ComedyClassifier().to(DEVICE)
    model.load_state_dict(torch.load('/content/features/best_classifier.pth'))
    model.eval()

    dataset = ComedyDataset(TEST_FEATURES_FILE, TEST_LABELS_FILE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    preds = []
    true_labels = []
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(DEVICE)
            outputs = model(features)
            batch_preds = torch.argmax(outputs, dim=1).cpu().numpy()
            preds.extend(batch_preds)
            true_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(true_labels, preds)
    f1 = f1_score(true_labels, preds)
    cm = confusion_matrix(true_labels, preds)
    print(f"Test Accuracy: {acc:.4f}, Test F1: {f1:.4f}")
    print("Confusion Matrix:\n", cm)

# Main execution
if __name__ == "__main__":
    # Train classifier
    print("Training classifier...")
    train_classifier()

    # Evaluate on test set
    print("Evaluating on test set...")
    evaluate_test_set()

    print("Testing phase complete!")