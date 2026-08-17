"""
IPL Cricket Match Win Prediction - Deep Learning (FFN)
=======================================================
Step 5: Feed-Forward Neural Network with PyTorch
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(
        f"Unsupported Python version {sys.version_info.major}.{sys.version_info.minor}. "
        "This project requires Python 3.12.x and the matching virtual environment. "
        f"Current interpreter: {sys.executable}"
    )

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, mean_absolute_error

PLOT_DIR = "outputs/plots"
RESULT_DIR = "outputs/results"
MODEL_DIR = "outputs/models"

for d in [PLOT_DIR, RESULT_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)


class CricketFFN(nn.Module):
    """Feed-Forward Neural Network for match prediction."""
    def __init__(self, input_dim):
        super(CricketFFN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


def train_ffn(X_train, X_test, y_train, y_test, epochs=100, batch_size=32, lr=0.001):
    """Train the FFN model."""
    print(f"\n{'='*60}")
    print("NEURAL NETWORK TRAINING (FFN)")
    print(f"{'='*60}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[DL] Using device: {device}")

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train.values).to(device)
    y_train_t = torch.FloatTensor(y_train.values).unsqueeze(1).to(device)
    X_test_t = torch.FloatTensor(X_test.values).to(device)
    y_test_t = torch.FloatTensor(y_test.values).unsqueeze(1).to(device)

    # DataLoader
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Model
    model = CricketFFN(X_train.shape[1]).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    print(f"[DL] Model architecture:\n{model}")
    print(f"[DL] Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'train_mae': [], 'val_mae': [],
    }

    best_val_acc = 0
    patience_counter = 0
    max_patience = 20

    for epoch in range(epochs):
        # Training
        model.train()
        epoch_loss = 0
        epoch_preds = []
        epoch_labels = []

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_preds.extend((outputs.detach().cpu().numpy() > 0.5).astype(int).flatten())
            epoch_labels.extend(batch_y.detach().cpu().numpy().flatten())

        train_loss = epoch_loss / len(train_loader)
        train_acc = accuracy_score(epoch_labels, epoch_preds)
        train_mae = mean_absolute_error(epoch_labels,
                                         [p for p in model(X_train_t).detach().cpu().numpy().flatten()])

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_test_t)
            val_loss = criterion(val_outputs, y_test_t).item()
            val_preds = (val_outputs.cpu().numpy() > 0.5).astype(int).flatten()
            val_acc = accuracy_score(y_test.values, val_preds)
            val_mae = mean_absolute_error(y_test.values, val_outputs.cpu().numpy().flatten())

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_mae'].append(train_mae)
        history['val_mae'].append(val_mae)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "ffn_best.pth"))
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"  [DL] Early stopping at epoch {epoch+1}")
                break

    # Load best model
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "ffn_best.pth"), weights_only=True))
    model.eval()

    # Final evaluation
    with torch.no_grad():
        final_outputs = model(X_test_t)
        final_preds = (final_outputs.cpu().numpy() > 0.5).astype(int).flatten()
        final_probs = final_outputs.cpu().numpy().flatten()

    final_acc = accuracy_score(y_test.values, final_preds)
    final_mae = mean_absolute_error(y_test.values, final_probs)

    print(f"\n[DL] Best FFN Accuracy: {final_acc:.4f}")
    print(f"[DL] Best FFN MAE: {final_mae:.4f}")

    return model, history, final_acc, final_preds, final_probs


def plot_training_history(history):
    """Plot training vs validation metrics."""
    print("[DL] Plotting training history...")

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss', color='#3498db', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', color='#e74c3c', linewidth=2)
    axes[0].set_title('Loss Over Epochs', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history['train_acc'], label='Train Accuracy', color='#2ecc71', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Accuracy', color='#f39c12', linewidth=2)
    axes[1].set_title('Training vs Validation Accuracy', fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # MAE
    axes[2].plot(history['train_mae'], label='Train MAE', color='#9b59b6', linewidth=2)
    axes[2].plot(history['val_mae'], label='Val MAE', color='#1abc9c', linewidth=2)
    axes[2].set_title('Mean Absolute Error Per Epoch', fontweight='bold')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('MAE')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.suptitle('Neural Network Training History', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "12_dl_training_history.png"))
    plt.close()
    print("[DL] Saved: 12_dl_training_history.png")


def plot_dl_evaluation(y_test, preds, probs):
    """Plot DL prediction analysis."""
    print("[DL] Plotting evaluation plots...")

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Actual vs Predicted scatter
    jitter = np.random.normal(0, 0.02, len(y_test))
    axes[0].scatter(y_test.values + jitter, probs, alpha=0.5, color='#3498db', edgecolor='white', s=60)
    axes[0].plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect prediction')
    axes[0].set_xlabel('Actual')
    axes[0].set_ylabel('Predicted Probability')
    axes[0].set_title('Actual vs Predicted (FFN)', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Residuals
    residuals = y_test.values - probs
    axes[1].scatter(probs, residuals, alpha=0.5, color='#e74c3c', edgecolor='white', s=60)
    axes[1].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[1].set_xlabel('Predicted Probability')
    axes[1].set_ylabel('Residual')
    axes[1].set_title('Residuals vs Predicted', fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    # Prediction error distribution
    axes[2].hist(residuals, bins=20, color='#2ecc71', edgecolor='white', alpha=0.8)
    axes[2].axvline(x=0, color='red', linestyle='--', linewidth=2)
    axes[2].set_xlabel('Prediction Error')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Distribution of Prediction Errors (FFN)', fontweight='bold')
    axes[2].grid(True, alpha=0.3)

    plt.suptitle('FFN Model Evaluation', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "13_dl_evaluation.png"))
    plt.close()
    print("[DL] Saved: 13_dl_evaluation.png")


def plot_ml_vs_dl(ml_results_df, dl_accuracy):
    """Final comparison: ML vs DL."""
    print("[DL] Plotting ML vs DL comparison...")

    fig, ax = plt.subplots(figsize=(14, 7))

    # Combine results
    all_results = ml_results_df[['Model', 'Accuracy']].copy()
    dl_row = pd.DataFrame([{'Model': 'FFN (Deep Learning)', 'Accuracy': dl_accuracy}])
    all_results = pd.concat([all_results, dl_row], ignore_index=True)
    all_results = all_results.sort_values('Accuracy', ascending=True)

    colors = ['#e74c3c' if m == 'FFN (Deep Learning)' else '#3498db'
              for m in all_results['Model']]

    bars = ax.barh(all_results['Model'], all_results['Accuracy'], color=colors)
    ax.set_xlabel('Accuracy')
    ax.set_title('Final Model Comparison — ML vs Deep Learning', fontsize=16, fontweight='bold')
    ax.set_xlim(0, 1)

    for bar, acc in zip(bars, all_results['Accuracy']):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{acc:.2%}', va='center', fontweight='bold', fontsize=10)

    ax.axvline(x=0.66, color='gray', linestyle='--', alpha=0.5, label='Old Baseline (66%)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "14_ml_vs_dl_comparison.png"))
    plt.close()
    print("[DL] Saved: 14_ml_vs_dl_comparison.png")


def run_deep_learning(X_train, X_test, y_train, y_test, ml_results_df):
    """Run complete DL pipeline."""
    model, history, dl_acc, preds, probs = train_ffn(
        X_train, X_test, y_train, y_test, epochs=100, batch_size=32, lr=0.001
    )
    plot_training_history(history)
    plot_dl_evaluation(y_test, preds, probs)
    plot_ml_vs_dl(ml_results_df, dl_acc)

    return model, dl_acc
