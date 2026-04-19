# =========================
# 🔧 1. Imports
# =========================
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm

# =========================
# ⚡ 1.1 GPU CHECK (IMPORTANT)
# =========================
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("❌ GPU not detected! Stop training to avoid slow CPU execution.")

print("GPU Name:", torch.cuda.get_device_name(0))

device = torch.device("cuda")

# =========================
# 📁 2. Load dataset paths
# =========================
DATASET_PATH = "resources/preprocessed_dataset/first_dataset"
classes = ["normal", "shoplifting"]

files = []
labels = []

for label, cls in enumerate(classes):
    folder = os.path.join(DATASET_PATH, cls)

    for f in os.listdir(folder):
        if f.endswith(".npy"):
            files.append(os.path.join(folder, f))
            labels.append(label)

files = np.array(files)
labels = np.array(labels)

# =========================
# ✂️ 3. Train/Val split
# =========================
train_files, val_files, train_labels, val_labels = train_test_split(
    files, labels, test_size=0.2, random_state=42, stratify=labels
)

# =========================
# 📦 4. Dataset class
# =========================
class ClipDataset(Dataset):
    def __init__(self, files, labels):
        self.files = files
        self.labels = labels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        clip = np.load(self.files[idx])  # (1, T, H, W)
        label = self.labels[idx]

        clip = torch.tensor(clip, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)

        return clip, label

# =========================
# 🔄 5. DataLoaders
# =========================
train_loader = DataLoader(
    ClipDataset(train_files, train_labels),
    batch_size=8,
    shuffle=True
)

val_loader = DataLoader(
    ClipDataset(val_files, val_labels),
    batch_size=8,
    shuffle=False
)

# =========================
# 🧠 6. 3D CNN Model
# =========================
class SimpleI3D(nn.Module):
    def __init__(self):
        super(SimpleI3D, self).__init__()

        self.conv1 = nn.Conv3d(1, 32, 3, padding=1)
        self.pool1 = nn.MaxPool3d(2)

        self.conv2 = nn.Conv3d(32, 64, 3, padding=1)
        self.pool2 = nn.MaxPool3d(2)

        self.conv3 = nn.Conv3d(64, 128, 3, padding=1)
        self.pool3 = nn.MaxPool3d(2)

        self.conv4 = nn.Conv3d(128, 256, 3, padding=1)
        self.pool4 = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.fc = nn.Linear(256, 2)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool1(x)

        x = torch.relu(self.conv2(x))
        x = self.pool2(x)

        x = torch.relu(self.conv3(x))
        x = self.pool3(x)

        x = torch.relu(self.conv4(x))
        x = self.pool4(x)

        x = x.view(x.size(0), -1)
        return self.fc(x)

model = SimpleI3D().to(device)

print("Model device:", next(model.parameters()).device)

# =========================
# ⚙️ 7. Loss & Optimizer
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# =========================
# 📊 8. Training setup
# =========================
EPOCHS = 15

train_losses = []
val_losses = []
train_accs = []
val_accs = []

best_acc = 0

# =========================
# 🚀 9. Training loop
# =========================
for epoch in range(EPOCHS):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for clips, labels in tqdm(train_loader):
        clips, labels = clips.to(device), labels.to(device)

        outputs = model(clips)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = total_loss / len(train_loader)
    train_acc = correct / total

    # =========================
    # 🔍 Validation
    # =========================
    model.eval()
    val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for clips, labels in val_loader:
            clips, labels = clips.to(device), labels.to(device)

            outputs = model(clips)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_loss = val_loss / len(val_loader)
    val_acc = correct / total

    # =========================
    # 💾 Save best model
    # =========================
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "best_model.pth")

    # =========================
    # 📊 Stats
    # =========================
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    print(f"""
Epoch {epoch+1}/{EPOCHS}
Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}
Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}
Best Val Acc: {best_acc:.4f}
""")

# =========================
# 📈 10. Plot results
# =========================
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.legend()
plt.title("Loss Curve")
plt.show()

plt.figure()
plt.plot(train_accs, label="Train Acc")
plt.plot(val_accs, label="Val Acc")
plt.legend()
plt.title("Accuracy Curve")
plt.show()

print("✅ Training complete. Best model saved as best_model.pth")