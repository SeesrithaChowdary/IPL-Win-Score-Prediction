"""
IPL Cricket Match Win Prediction - LSTM Model
================================================
Sequence-based LSTM prediction using PyTorch
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, classification_report

PLOT_DIR = "outputs/plots"
MODEL_DIR = "outputs/models"
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


class CricketLSTM(nn.Module):
    """LSTM model for cricket match win prediction."""
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.3):
        super(CricketLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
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
        # x shape: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)

        # Attention mechanism
        attn_weights = self.attention(lstm_out)  # (batch, seq_len, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)
        context = torch.sum(lstm_out * attn_weights, dim=1)  # (batch, hidden*2)

        return self.classifier(context)


def create_sequences(X, y, seq_length=5):
    """Create sequences from tabular data for LSTM input."""
    sequences = []
    labels = []

    for i in range(len(X) - seq_length + 1):
        seq = X[i:i + seq_length]
        label = y[i + seq_length - 1]
        sequences.append(seq)
        labels.append(label)

    return np.array(sequences), np.array(labels)


def train_lstm(X_train, X_test, y_train, y_test, epochs=150, batch_size=32, lr=0.001):
    """Train LSTM model."""
    print(f"\n{'='*60}")
    print("LSTM MODEL TRAINING")
    print(f"{'='*60}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[LSTM] Device: {device}")

    seq_length = min(5, len(X_train) // 10)
    if seq_length < 2:
        seq_length = 2

    # Create sequences
    X_train_seq, y_train_seq = create_sequences(X_train.values, y_train.values, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test.values, y_test.values, seq_length)

    print(f"[LSTM] Sequence length: {seq_length}")
    print(f"[LSTM] Train sequences: {X_train_seq.shape}")
    print(f"[LSTM] Test sequences: {X_test_seq.shape}")

    if len(X_test_seq) == 0:
        print("[LSTM] Not enough test data for sequences, using non-sequential approach")
        X_train_seq = X_train.values.reshape(-1, 1, X_train.shape[1])
        y_train_seq = y_train.values
        X_test_seq = X_test.values.reshape(-1, 1, X_test.shape[1])
        y_test_seq = y_test.values

    # Tensors
    X_train_t = torch.FloatTensor(X_train_seq).to(device)
    y_train_t = torch.FloatTensor(y_train_seq).unsqueeze(1).to(device)
    X_test_t = torch.FloatTensor(X_test_seq).to(device)
    y_test_t = torch.FloatTensor(y_test_seq).unsqueeze(1).to(device)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Model
    input_dim = X_train_seq.shape[2]
    model = CricketLSTM(input_dim=input_dim, hidden_dim=64, num_layers=2).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"[LSTM] Architecture:\n{model}")
    print(f"[LSTM] Parameters: {sum(p.numel() for p in model.parameters()):,}")

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0
    patience = 25
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        all_preds, all_labels = [], []

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            all_preds.extend((outputs.detach().cpu().numpy() > 0.5).astype(int).flatten())
            all_labels.extend(batch_y.cpu().numpy().flatten())

        scheduler.step()
        train_loss = epoch_loss / len(train_loader)
        train_acc = accuracy_score(all_labels, all_preds)

        model.eval()
        with torch.no_grad():
            val_out = model(X_test_t)
            val_loss = criterion(val_out, y_test_t).item()
            val_preds = (val_out.cpu().numpy() > 0.5).astype(int).flatten()
            val_acc = accuracy_score(y_test_seq, val_preds)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"TLoss: {train_loss:.4f} | VLoss: {val_loss:.4f} | "
                  f"TAcc: {train_acc:.4f} | VAcc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "lstm_best.pth"))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  [LSTM] Early stopping at epoch {epoch+1}")
                break

    # Load best
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "lstm_best.pth"), weights_only=True))
    model.eval()

    with torch.no_grad():
        final_out = model(X_test_t)
        final_preds = (final_out.cpu().numpy() > 0.5).astype(int).flatten()
        final_probs = final_out.cpu().numpy().flatten()

    final_acc = accuracy_score(y_test_seq, final_preds)
    print(f"\n[LSTM] Best Accuracy: {final_acc:.4f}")
    print(f"[LSTM] Classification Report:\n{classification_report(y_test_seq, final_preds, target_names=['Team2 Wins', 'Team1 Wins'], zero_division=0)}")

    # Plot LSTM training history
    plot_lstm_history(history)

    return model, final_acc, history


def plot_lstm_history(history):
    """Plot LSTM training history."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].plot(history['train_loss'], label='Train Loss', color='#3498db', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', color='#e74c3c', linewidth=2)
    axes[0].set_title('LSTM - Loss Over Epochs', fontweight='bold', fontsize=13)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['train_acc'], label='Train Accuracy', color='#2ecc71', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Accuracy', color='#f39c12', linewidth=2)
    axes[1].set_title('LSTM - Accuracy Over Epochs', fontweight='bold', fontsize=13)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('LSTM (Bi-directional + Attention) Training History', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "18_lstm_training_history.png"), dpi=200)
    plt.close()
    print("[LSTM] Saved: 18_lstm_training_history.png")
