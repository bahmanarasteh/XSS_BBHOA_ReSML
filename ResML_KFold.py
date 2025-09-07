import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim

# ==============================
# Setup output folder
# ==============================
output_dir = "ReSML_results"
os.makedirs(output_dir, exist_ok=True)

# ==============================
# Load dataset
# ==============================
df = pd.read_csv("XSSFullData.csv")

# Separate features and labels
X = df.drop(columns=['Class'])
y = df['Class']

# Encode labels if not numeric
if y.dtype == 'object':
    y = LabelEncoder().fit_transform(y)

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================
# PCA Visualization
# ==============================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
pca_df['Class'] = y

# Plot Class Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Class', data=pca_df)
plt.title("Class Distribution")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "class_distribution.png"))
plt.close()

# Plot PCA Projection
plt.figure(figsize=(8, 6))
sns.scatterplot(x='PC1', y='PC2', hue='Class', data=pca_df, palette='Set1')
plt.title("PCA - 2D Projection")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "pca_projection.png"))
plt.close()

# ==============================
# ResMLP Definition
# ==============================
class ResMLPBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        residual = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return self.norm(x + residual)

class ResMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_blocks=4, num_classes=2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.Sequential(*[ResMLPBlock(hidden_dim) for _ in range(num_blocks)])
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.blocks(x)
        return self.classifier(x)

# ==============================
# Custom Dataset
# ==============================
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ==============================
# K-Fold Setup
# ==============================
X_np = X_scaled
y_np = np.array(y)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

input_dim = X_np.shape[1]
num_classes = len(np.unique(y_np))
batch_size = 64
num_epochs = 30
learning_rate = 1e-3

fold = 1
results = []

for train_idx, val_idx in kf.split(X_np):
    print(f"\n=== Fold {fold} ===")
    
    X_train, X_val = X_np[train_idx], X_np[val_idx]
    y_train, y_val = y_np[train_idx], y_np[val_idx]

    train_loader = torch.utils.data.DataLoader(CustomDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(CustomDataset(X_val, y_val), batch_size=batch_size)

    model = ResMLP(input_dim=input_dim, hidden_dim=256, num_blocks=4, num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    # Evaluation
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    report_dict = classification_report(all_labels, all_preds, output_dict=True)
    report_str = classification_report(all_labels, all_preds)

    print(f"Fold {fold} Accuracy: {acc:.4f}")
    print(report_str)

    # Save classification report
    pd.DataFrame(report_dict).transpose().to_csv(os.path.join(output_dir, f"classification_report_fold{fold}.csv"))

    # Save model
    torch.save(model.state_dict(), os.path.join(output_dir, f"resmlp_fold{fold}.pth"))

    results.append({"Fold": fold, "Accuracy": acc})
    fold += 1

# ==============================
# Save Accuracy Results
# ==============================
results_df = pd.DataFrame(results)
results_df.loc[len(results_df)] = ["Average", results_df["Accuracy"].mean()]
results_df.to_csv(os.path.join(output_dir, "cross_validation_results.csv"), index=False)

print("\nAverage Accuracy over 5 folds:", results_df["Accuracy"].mean())
