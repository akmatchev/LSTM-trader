#!/usr/bin/env python3
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from models.correlation_model import LSTMForecaster
import matplotlib.pyplot as plt

class SequenceDataset(Dataset):
    def __init__(self, series, seq_len=9):
        """
        series: pd.Series of shape (T,)
        seq_len: number of past timesteps to use as input
        """
        data = series.values
        X, y = [], []
        # build windows of length seq_len + 1
        for i in range(len(data) - seq_len):
            window = data[i : i + seq_len + 1]    # shape (seq_len+1,)
            X.append(window[:-1].reshape(seq_len, 1))  # (seq_len,1)
            y.append([window[-1]])                   # scalar target
        self.X = torch.FloatTensor(X)  # (N, seq_len, 1)
        self.y = torch.FloatTensor(y)  # (N, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def plot_loss_vs_epoch(loss_history):
    """
    Plots training loss over epochs.

    Args:
        loss_history (List[float]): list of average losses, one entry per epoch
    """
    epochs = range(1, len(loss_history) + 1)
    plt.figure()
    plt.plot(epochs, loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss vs. Epoch")
    plt.tight_layout()
    plt.show()

def train():
    # 1) locate the processed CSV
    project_root = Path(__file__).resolve().parents[2]
    csv_path = project_root / "data" / "processed_data" / "A_processed.csv"
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)

    # 2) pick one column to forecast
    series = df["Close"].dropna()

    # 3) dataset & dataloader
    seq_len = 9
    dataset = SequenceDataset(series, seq_len=seq_len)
    loader  = DataLoader(dataset, batch_size=32, shuffle=True)

    # 4) model, device, optimizer, loss
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = LSTMForecaster(input_size=1, hidden_size=50).to(device)
    optim  = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    # 5) training loop
    epochs = 100
    loss_history = []
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optim.zero_grad()
            pred = model(X_batch)            # (batch_size, 1)
            loss = loss_fn(pred, y_batch)    # MSE
            loss.backward()
            optim.step()
            total_loss += loss.item() * X_batch.size(0)

        avg_loss = total_loss / len(dataset)
        loss_history.append(avg_loss)
        print(f"Epoch {epoch:2d}/{epochs} — Loss: {avg_loss:.6f}")

    print("✅ Training complete")
    return loss_history

if __name__ == "__main__":
    # loss_history = train()
    # plot_loss_vs_epoch(loss_history)
    print("hi")
    # test push

