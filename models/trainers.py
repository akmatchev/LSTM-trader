#!/usr/bin/env python3
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from models.correlation_model import SimpleLSTMForecaster, StackedLSTMForecaster, BidirectionalLSTMForecaster, Seq2SeqLSTMForecaster, AttentionLSTMForecaster
import torch.optim as optim
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random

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
            window = data[i : i + seq_len + 1]   
            X.append(window[:-1].reshape(seq_len, 1)) 
            y.append([window[-1]])                
        self.X = torch.FloatTensor(X)  
        self.y = torch.FloatTensor(y) 

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class Seq2SeqDataset(Dataset):
    def __init__(self, series: pd.Series, src_len: int, tgt_len: int):
        data = series.values
        X, Y = [], []
        for i in range(len(data) - src_len - tgt_len + 1):
            src = data[i : i + src_len]
            tgt = data[i + src_len : i + src_len + tgt_len]
            X.append(src.reshape(src_len, 1))
            Y.append(tgt.reshape(tgt_len, 1))
        self.X = torch.FloatTensor(X)
        self.Y = torch.FloatTensor(Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

    
class SimpleLSTMForecasterTrainer:
    def __init__(self,
                 seq_len: int = 9,
                 hidden_size: int = 50,
                 lr: float = 1e-3,
                 batch_size: int = 32,
                 device: torch.device = None,
                 checkpoint_dir: Path = None):
        self.seq_len     = seq_len
        self.batch_size  = batch_size
        self.device      = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model       = SimpleLSTMForecaster(input_size=1, hidden_size=hidden_size).to(self.device)
        self.optim       = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn     = torch.nn.MSELoss()
        self.loss_history = []

        # Checkpoint setup
        if checkpoint_dir is None:
            here = Path(__file__).resolve().parent
            checkpoint_dir = here.parent / "checkpoints" / "simple_lstm"
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.checkpoint_dir / f"model_seq{seq_len}_hidden{hidden_size}_lr{lr}_batch{batch_size}.pt"

    @staticmethod
    def load_series(ticker: str,
                    data_dir: Path = None) -> pd.Series:
        """
        Load a single-column time series for the given ticker.

        :param ticker: e.g. "AAPL"
        :param column: which column to return, default "Close"
        :param data_dir: root folder for processed CSVs; 
                         defaults to ai_prac/data/processed_data
        :return: pd.Series indexed by date
        """
        # resolve default data_dir relative to this file
        if data_dir is None:
            here = Path(__file__).resolve().parent  # …/models
            data_dir = here.parent / "data" / "processed_data"

        filepath = data_dir / f"{ticker}_processed.csv"
        if not filepath.exists():
            raise FileNotFoundError(f"Cannot find {filepath}")

        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        # if column not in df.columns:
        #     raise KeyError(f"Column '{column}' not in {filepath.name}")

        return df

    def _make_loader(self, series: pd.Series):
        ds = SequenceDataset(series, seq_len=self.seq_len)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True), ds

    def train(self,
              series: pd.Series,
              epochs: int = 100) -> None:
        loader, dataset = self._make_loader(series)
        self.loss_history.clear()

        if self.load_checkpoint():
            print("✅ Model loaded from checkpoint, skipping training.")
            return

        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            self.model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                self.optim.zero_grad()
                pred = self.model(Xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optim.step()
                total_loss += loss.item() * Xb.size(0)

            avg = total_loss / len(dataset)
            self.loss_history.append(avg)
            print(f"Epoch {epoch}/{epochs} — Loss: {avg:.6f}")

        print("✅ Training complete")
        self.save_checkpoint()

    def retrain(self, series: pd.Series, epochs: int = 100) -> None:
        """Forces retraining even if a checkpoint exists."""
        loader, dataset = self._make_loader(series)
        self.loss_history.clear() # Clear history for new training session

        print(f"Starting forced retraining for {epochs} epochs")
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            self.model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                self.optim.zero_grad()
                pred = self.model(Xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optim.step()
                total_loss += loss.item() * Xb.size(0)

            avg = total_loss / len(dataset)
            self.loss_history.append(avg)
            print(f"Epoch {epoch}/{epochs} — Loss: {avg:.6f}")

        print("Retraining complete")
        self.save_checkpoint()

    def save_checkpoint(self):
        print(f"Saving checkpoint to {self.checkpoint_path}")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optim.state_dict(),
            'loss_history': self.loss_history,
        }, self.checkpoint_path)

    def load_checkpoint(self) -> bool:
        if self.checkpoint_path.exists():
            print(f"💾 Loading checkpoint from {self.checkpoint_path}")
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optim.load_state_dict(checkpoint['optimizer_state_dict'])
            self.loss_history = checkpoint.get('loss_history', []) # For backward compatibility
            print("✅ Checkpoint loaded")
            return True
        return False

    def evaluate(self, series: pd.Series):
        """
        Runs the model over the *entire* series (excluding the first seq_len points),
        and returns two pandas.Series: (predictions, actuals), aligned by date.
        """
        # build non‐shuffled loader so we preserve order
        ds = SequenceDataset(series, seq_len=self.seq_len)
        loader = DataLoader(ds, batch_size=1, shuffle=False)

        preds, actuals, dates = [], [], []
        self.model.eval()
        with torch.no_grad():
            for i, (Xb, yb) in enumerate(loader):
                Xb = Xb.to(self.device)
                p = self.model(Xb).cpu().item()
                preds.append(p)
                actuals.append(yb.item())
                # align: first target is at series.index[seq_len]
                dates.append(series.index[self.seq_len + i])

        preds = pd.Series(preds, index=dates, name="predicted")
        actuals = pd.Series(actuals, index=dates, name="actual")
        return preds, actuals

    def plot_loss(self):
        epochs = range(1, len(self.loss_history) + 1)
        plt.figure()
        plt.plot(epochs, self.loss_history)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss vs. Epoch")
        plt.tight_layout()
        plt.show()

    def plot_predictions(self,
                         preds: pd.Series,
                         actuals: pd.Series):
        plt.figure()
        plt.plot(actuals, label="Actual")
        plt.plot(preds,  label="Predicted")
        plt.xlabel("Date")
        plt.ylabel("Value")
        plt.title("LSTM Next-Day Predictions vs. Actuals")
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    def compute_profit(self,
                       price_series: pd.Series,
                       preds: pd.Series) -> pd.Series:
        """
        Given:
          price_series: full pd.Series of actual prices (indexed by date)
          preds:        predicted next-day prices, a pd.Series aligned by date
        Returns:
          profit_t = (p_t - p_{t-1}) if pred_t > p_{t-1},
                     (p_{t-1} - p_t) otherwise,
          as a pd.Series indexed by the same dates as preds.
        """
        # align last-day prices to each prediction date
        last_prices = price_series.shift(-1).reindex(preds.index)
        actuals     = price_series.reindex(preds.index)

        profit = np.where(
            preds.values > last_prices.values,
            actuals.values - last_prices.values,   # long
            last_prices.values - actuals.values    # short
        )

        return pd.Series(profit, index=preds.index, name="profit")
    
    def plot_profit_basic_strategy(self, profit_series: pd.Series):
        """
        Plots daily profit and cumulative profit from the LSTM predictions.
        
        Args:
            profit_series: pd.Series of per-day profit indexed by date.
        """
        cum_profit = profit_series.cumsum()

        plt.figure()
        plt.plot(profit_series.index, profit_series.values, label="Daily Profit")
        plt.plot(cum_profit.index,     cum_profit.values,     label="Cumulative Profit")
        plt.axhline(0, linestyle="--", linewidth=1)
        plt.xlabel("Date")
        plt.ylabel("Profit")
        plt.title("LSTM Strategy Profit")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_predicted_change(self,
                              price_series: pd.Series,
                              preds: pd.Series):
        """
        Plots the model's predicted change:
          Δhat_t = hat_p_t - p_{t-1}
        for each date t in preds.index.
        """
        last_prices     = price_series.shift(-1).reindex(preds.index)
        predicted_diff  = preds - last_prices

        plt.figure()
        plt.plot(predicted_diff.index, predicted_diff.values)
        plt.axhline(0, linestyle='--')
        plt.xlabel("Date")
        plt.ylabel("Predicted Change")
        plt.title("LSTM Predicted Next-Day Change vs. Last-Day Price")
        plt.tight_layout()
        plt.show()

    def plot_price_vs_cum_profit(self, price_series: pd.Series, profit_series: pd.Series, filename_prefix: str) -> str:
        """
        Plots the stock price and the cumulative profit on the same time axis,
        using a single y-axis. Saves the plot to a file and returns the path.
        """
        cum_profit    = profit_series.cumsum()
        aligned_price = price_series.reindex(cum_profit.index)

        fig, ax = plt.subplots(figsize=(14, 10)) # Use a single axis

        ax.plot(aligned_price.index,
                aligned_price.values,
                color="tab:blue",
                label="Stock Price")
        ax.plot(cum_profit.index, # Plot cumulative profit on the same axis
                cum_profit.values,
                color="tab:orange",
                label="Cumulative Profit")

        ax.set_xlabel("Date")
        ax.set_ylabel("Value") # Use a single ylabel
        # ax.tick_params(axis="y", labelcolor="tab:blue") # Remove second y-axis params

        # ax2 = ax1.twinx() # Remove twinx axis
        # ax2.plot(cum_profit.index,
        #         cum_profit.values,
        #         color="tab:orange",
        #         label="Cumulative Profit")
        # ax2.set_ylabel("Cumulative Profit", color="tab:orange") # Remove second ylabel
        # ax2.tick_params(axis="y", labelcolor="tab:orange")

        # combine legends from both axes # Simplify legend
        # lines_1, labels_1 = ax1.get_legend_handles_labels()
        # lines_2, labels_2 = ax2.get_legend_handles_labels()
        # ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")
        ax.legend(loc="upper left")


        # Construct save path
        plots_dir = Path(__file__).resolve().parent.parent / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        safe_filename_prefix = "".join(c if c.isalnum() or c in ['_', '-'] else '_' for c in filename_prefix)
        save_path = plots_dir / f"{safe_filename_prefix}_price_vs_cum_profit.png"

        title_str = filename_prefix.replace('_', ' ').title()
        plt.title(f"Stock Price vs. Cum. Profit ({title_str})")
        plt.tight_layout()
        # plt.show() # Replaced with savefig
        plt.savefig(save_path)
        plt.close(fig) # Close the specific figure
        return str(save_path)

    def predict(self, series_data: pd.Series) -> pd.Series:
        """
        Predicts profits for the given series data.
        This method is designed to be called by the Comparison class.
        It assumes the model is already trained or will be trained/loaded by evaluate.
        """
        preds, _ = self.evaluate(series_data)
        profit_series = self.compute_profit(series_data, preds)
        return profit_series

class StackedLSTMForecasterTrainer:
    def __init__(
        self,
        seq_len: int = 9,
        hidden_size: int = 50,
        num_layers: int = 3,
        dropout: float = 0.2,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: torch.device = None,
        checkpoint_dir: Path = None
    ):
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = StackedLSTMForecaster(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        ).to(self.device)
        self.optim = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.loss_history = []

        # Checkpoint setup
        if checkpoint_dir is None:
            here = Path(__file__).resolve().parent
            checkpoint_dir = here.parent / "checkpoints" / "stacked_lstm"
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.checkpoint_dir / f"model_seq{seq_len}_hidden{hidden_size}_layers{num_layers}_drop{dropout}_lr{lr}_batch{batch_size}.pt"

    @staticmethod
    def load_series(ticker: str, data_dir: Path = None) -> pd.Series:
        if data_dir is None:
            here = Path(__file__).resolve().parent
            data_dir = here.parent / 'data' / 'processed_data'
        filepath = data_dir / f"{ticker}_processed.csv"
        if not filepath.exists():
            raise FileNotFoundError(f"Cannot find {filepath}")
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        return df

    def _make_loader(self, series: pd.Series):
        ds = SequenceDataset(series, seq_len=self.seq_len)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True), ds

    def train(self, series: pd.Series, epochs: int = 100) -> None:
        loader, dataset = self._make_loader(series)
        self.loss_history.clear()

        if self.load_checkpoint():
            print("✅ Model loaded from checkpoint, skipping training.")
            return

        for epoch in range(1, epochs + 1):
            total = 0.0
            self.model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                self.optim.zero_grad()
                pred = self.model(Xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optim.step()
                total += loss.item() * Xb.size(0)
            avg = total / len(dataset)
            self.loss_history.append(avg)
            print(f"Epoch {epoch}/{epochs} — Loss: {avg:.6f}")
        print("✅ Training complete")
        self.save_checkpoint()

    def retrain(self, series: pd.Series, epochs: int = 100) -> None:
        """Forces retraining even if a checkpoint exists."""
        loader, dataset = self._make_loader(series)
        self.loss_history.clear()

        print(f"🔥 Starting forced retraining for {epochs} epochs...")
        for epoch in range(1, epochs + 1):
            total = 0.0
            self.model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                self.optim.zero_grad()
                pred = self.model(Xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optim.step()
                total += loss.item() * Xb.size(0)
            avg = total / len(dataset)
            self.loss_history.append(avg)
            print(f"Epoch {epoch}/{epochs} — Loss: {avg:.6f}")
        print("✅ Retraining complete")
        self.save_checkpoint()

    def save_checkpoint(self):
        print(f"💾 Saving checkpoint to {self.checkpoint_path}")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optim.state_dict(),
            'loss_history': self.loss_history,
        }, self.checkpoint_path)

    def load_checkpoint(self) -> bool:
        if self.checkpoint_path.exists():
            print(f"💾 Loading checkpoint from {self.checkpoint_path}")
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optim.load_state_dict(checkpoint['optimizer_state_dict'])
            self.loss_history = checkpoint.get('loss_history', [])
            print("✅ Checkpoint loaded")
            return True
        return False

    def evaluate(self, series: pd.Series):
        ds = SequenceDataset(series, seq_len=self.seq_len)
        loader = DataLoader(ds, batch_size=1, shuffle=False)
        preds, actuals, dates = [], [], []
        self.model.eval()
        with torch.no_grad():
            for i, (Xb, yb) in enumerate(loader):
                Xb = Xb.to(self.device)
                p = self.model(Xb).cpu().item()
                preds.append(p)
                actuals.append(yb.item())
                dates.append(series.index[self.seq_len + i])
        return (
            pd.Series(preds, index=dates, name="predicted"),
            pd.Series(actuals, index=dates, name="actual")
        )

    def plot_loss(self):
        plt.figure()
        plt.plot(range(1, len(self.loss_history)+1), self.loss_history)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss vs Epoch")
        plt.tight_layout()
        plt.show()

    def plot_predictions(self, preds: pd.Series, actuals: pd.Series):
        plt.figure()
        plt.plot(actuals, label="Actual")
        plt.plot(preds, label="Predicted")
        plt.xlabel("Date")
        plt.ylabel("Value")
        plt.title("Predictions vs Actuals")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_profit_basic_strategy(self, profit_series: pd.Series):
        """
        Plots daily profit and cumulative profit from the LSTM predictions.
        
        Args:
            profit_series: pd.Series of per-day profit indexed by date.
        """
        cum_profit = profit_series.cumsum()

        plt.figure()
        plt.plot(profit_series.index, profit_series.values, label="Daily Profit")
        plt.plot(cum_profit.index,     cum_profit.values,     label="Cumulative Profit")
        plt.axhline(0, linestyle="--", linewidth=1)
        plt.xlabel("Date")
        plt.ylabel("Profit")
        plt.title("LSTM Strategy Profit")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_predicted_change(self,
                              price_series: pd.Series,
                              preds: pd.Series):
        """
        Plots the model's predicted change:
          Δhat_t = hat_p_t - p_{t-1}
        for each date t in preds.index.
        """
        last_prices     = price_series.shift(-1).reindex(preds.index)
        predicted_diff  = preds - last_prices

        plt.figure()
        plt.plot(predicted_diff.index, predicted_diff.values)
        plt.axhline(0, linestyle='--')
        plt.xlabel("Date")
        plt.ylabel("Predicted Change")
        plt.title("LSTM Predicted Next-Day Change vs. Last-Day Price")
        plt.tight_layout()
        plt.show()

    def plot_price_vs_cum_profit(self, price_series: pd.Series, profit_series: pd.Series, filename_prefix: str) -> str:
        """
        Plots the stock price (left axis) and the cumulative profit (right axis)
        on the same time axis, with different colors and legends.
        Saves the plot to a file and returns the path.
        """
        cum_profit    = profit_series.cumsum()
        aligned_price = price_series.reindex(cum_profit.index)

        fig, ax = plt.subplots(figsize=(14, 10)) # Create figure and axes
        ax.plot(aligned_price.index,
                aligned_price.values,
                color="tab:blue",
                label="Stock Price")
        ax.plot(cum_profit.index, # Plot cumulative profit on the same axis
                cum_profit.values,
                color="tab:orange",
                label="Cumulative Profit")
        ax.set_xlabel("Date")
        ax.set_ylabel("Value") # Use a single ylabel
        # ax1.tick_params(axis="y", labelcolor="tab:blue")

        # ax2 = ax1.twinx()
        # ax2.plot(cum_profit.index,
        #         cum_profit.values,
        #         color="tab:orange",
        #         label="Cumulative Profit")
        # ax2.set_ylabel("Cumulative Profit", color="tab:orange")
        # ax2.tick_params(axis="y", labelcolor="tab:orange")

        # combine legends from both axes # Simplify legend
        # lines_1, labels_1 = ax1.get_legend_handles_labels()
        # lines_2, labels_2 = ax2.get_legend_handles_labels()
        # ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")
        ax.legend(loc="upper left")

        # Construct save path
        plots_dir = Path(__file__).resolve().parent.parent / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        safe_filename_prefix = "".join(c if c.isalnum() or c in ['_', '-'] else '_' for c in filename_prefix)
        save_path = plots_dir / f"{safe_filename_prefix}_price_vs_cum_profit.png"

        title_str = filename_prefix.replace('_', ' ').title()
        plt.title(f"Stock Price vs. Cum. Profit ({title_str})")
        plt.tight_layout()
        # plt.show() # Replaced with savefig
        plt.savefig(save_path)
        plt.close(fig) # Close the specific figure
        return str(save_path)

    def compute_profit(self,
                       price_series: pd.Series,
                       preds: pd.Series) -> pd.Series:
        """
        Given:
          price_series: full pd.Series of actual prices (indexed by date)
          preds:        predicted next-day prices, a pd.Series aligned by date
        Returns:
          profit_t = (p_t - p_{t-1}) if pred_t > p_{t-1},
                     (p_{t-1} - p_t) otherwise,
          as a pd.Series indexed by the same dates as preds.
        """
        # align last-day prices to each prediction date
        last_prices = price_series.shift(-1).reindex(preds.index)
        actuals     = price_series.reindex(preds.index)

        profit = np.where(
            preds.values > last_prices.values,
            actuals.values - last_prices.values,   # long
            last_prices.values - actuals.values    # short
        )

        return pd.Series(profit, index=preds.index, name="profit")

    def predict(self, series_data: pd.Series) -> pd.Series:
        """
        Predicts profits for the given series data.
        This method is designed to be called by the Comparison class.
        It assumes the model is already trained or will be trained/loaded by evaluate.
        """
        preds, _ = self.evaluate(series_data)
        profit_series = self.compute_profit(series_data, preds)
        return profit_series

class BidirectionalLSTMForecasterTrainer:
    def __init__(
        self,
        seq_len: int = 9,
        hidden_size: int = 50,
        num_layers: int = 1,
        dropout: float = 0.0,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: torch.device = None,
        checkpoint_dir: Path = None
    ):
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = BidirectionalLSTMForecaster(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        ).to(self.device)
        self.optim = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.loss_history = []

        # Checkpoint setup
        if checkpoint_dir is None:
            here = Path(__file__).resolve().parent
            checkpoint_dir = here.parent / "checkpoints" / "bidirectional_lstm"
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.checkpoint_dir / f"model_seq{seq_len}_hidden{hidden_size}_layers{num_layers}_drop{dropout}_lr{lr}_batch{batch_size}.pt"

    @staticmethod
    def load_series(ticker: str, data_dir: Path = None) -> pd.Series:
        if data_dir is None:
            here = Path(__file__).resolve().parent
            data_dir = here.parent / 'data' / 'processed_data'
        filepath = data_dir / f"{ticker}_processed.csv"
        if not filepath.exists():
            raise FileNotFoundError(f"Cannot find {filepath}")
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        return df

    def _make_loader(self, series: pd.Series):
        ds = SequenceDataset(series, seq_len=self.seq_len)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True), ds

    def train(self, series: pd.Series, epochs: int = 100) -> None:
        loader, dataset = self._make_loader(series)
        self.loss_history.clear()

        if self.load_checkpoint():
            print("✅ Model loaded from checkpoint, skipping training.")
            return

        for epoch in range(1, epochs + 1):
            total = 0.0
            self.model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                self.optim.zero_grad()
                pred = self.model(Xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optim.step()
                total += loss.item() * Xb.size(0)
            avg = total / len(dataset)
            self.loss_history.append(avg)
            print(f"Epoch {epoch}/{epochs} — Loss: {avg:.6f}")
        print("✅ Training complete")
        self.save_checkpoint()

    def retrain(self, series: pd.Series, epochs: int = 100) -> None:
        """Forces retraining even if a checkpoint exists."""
        loader, dataset = self._make_loader(series)
        self.loss_history.clear()

        print(f"🔥 Starting forced retraining for {epochs} epochs...")
        for epoch in range(1, epochs + 1):
            total = 0.0
            self.model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                self.optim.zero_grad()
                pred = self.model(Xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optim.step()
                total += loss.item() * Xb.size(0)
            avg = total / len(dataset)
            self.loss_history.append(avg)
            print(f"Epoch {epoch}/{epochs} — Loss: {avg:.6f}")
        print("✅ Retraining complete")
        self.save_checkpoint()

    def save_checkpoint(self):
        print(f"💾 Saving checkpoint to {self.checkpoint_path}")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optim.state_dict(),
            'loss_history': self.loss_history,
        }, self.checkpoint_path)

    def load_checkpoint(self) -> bool:
        if self.checkpoint_path.exists():
            print(f"💾 Loading checkpoint from {self.checkpoint_path}")
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optim.load_state_dict(checkpoint['optimizer_state_dict'])
            self.loss_history = checkpoint.get('loss_history', [])
            print("✅ Checkpoint loaded")
            return True
        return False

    def evaluate(self, series: pd.Series):
        loader = DataLoader(SequenceDataset(series, seq_len=self.seq_len), batch_size=1, shuffle=False)
        preds, actuals, dates = [], [], []
        self.model.eval()
        with torch.no_grad():
            for i, (Xb, yb) in enumerate(loader):
                Xb = Xb.to(self.device)
                p = self.model(Xb).cpu().item()
                preds.append(p)
                actuals.append(yb.item())
                dates.append(series.index[self.seq_len + i])
        return pd.Series(preds, index=dates, name="predicted"), pd.Series(actuals, index=dates, name="actual")

    def plot_loss(self):
        plt.figure()
        plt.plot(range(1, len(self.loss_history) + 1), self.loss_history)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss vs Epoch")
        plt.tight_layout()
        plt.show()

    def plot_predictions(self, preds: pd.Series, actuals: pd.Series):
        plt.figure()
        plt.plot(actuals, label="Actual")
        plt.plot(preds, label="Predicted")
        plt.xlabel("Date")
        plt.ylabel("Value")
        plt.title("Predictions vs Actuals")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_profit_basic_strategy(self, profit_series: pd.Series):
        """
        Plots daily profit and cumulative profit from the LSTM predictions.
        
        Args:
            profit_series: pd.Series of per-day profit indexed by date.
        """
        cum_profit = profit_series.cumsum()

        plt.figure()
        plt.plot(profit_series.index, profit_series.values, label="Daily Profit")
        plt.plot(cum_profit.index,     cum_profit.values,     label="Cumulative Profit")
        plt.axhline(0, linestyle="--", linewidth=1)
        plt.xlabel("Date")
        plt.ylabel("Profit")
        plt.title("LSTM Strategy Profit")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_predicted_change(self,
                              price_series: pd.Series,
                              preds: pd.Series):
        """
        Plots the model's predicted change:
          Δhat_t = hat_p_t - p_{t-1}
        for each date t in preds.index.
        """
        last_prices     = price_series.shift(-1).reindex(preds.index)
        predicted_diff  = preds - last_prices

        plt.figure()
        plt.plot(predicted_diff.index, predicted_diff.values)
        plt.axhline(0, linestyle='--')
        plt.xlabel("Date")
        plt.ylabel("Predicted Change")
        plt.title("LSTM Predicted Next-Day Change vs. Last-Day Price")
        plt.tight_layout()
        plt.show()

    def plot_price_vs_cum_profit(self, price_series: pd.Series, profit_series: pd.Series, filename_prefix: str) -> str:
        """
        Plots the stock price (left axis) and the cumulative profit (right axis)
        on the same time axis, with different colors and legends.
        Saves the plot to a file and returns the path.
        """
        cum_profit    = profit_series.cumsum()
        aligned_price = price_series.reindex(cum_profit.index)

        fig, ax = plt.subplots(figsize=(14, 10)) # Create figure and axes
        ax.plot(aligned_price.index,
                aligned_price.values,
                color="tab:blue",
                label="Stock Price")
        ax.plot(cum_profit.index, # Plot cumulative profit on the same axis
                cum_profit.values,
                color="tab:orange",
                label="Cumulative Profit")
        ax.set_xlabel("Date")
        ax.set_ylabel("Value") # Use a single ylabel
        # ax1.tick_params(axis="y", labelcolor="tab:blue")

        # ax2 = ax1.twinx()
        # ax2.plot(cum_profit.index,
        #         cum_profit.values,
        #         color="tab:orange",
        #         label="Cumulative Profit")
        # ax2.set_ylabel("Cumulative Profit", color="tab:orange")
        # ax2.tick_params(axis="y", labelcolor="tab:orange")

        # combine legends from both axes # Simplify legend
        # lines_1, labels_1 = ax1.get_legend_handles_labels()
        # lines_2, labels_2 = ax2.get_legend_handles_labels()
        # ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")
        ax.legend(loc="upper left")

        # Construct save path
        plots_dir = Path(__file__).resolve().parent.parent / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        safe_filename_prefix = "".join(c if c.isalnum() or c in ['_', '-'] else '_' for c in filename_prefix)
        save_path = plots_dir / f"{safe_filename_prefix}_price_vs_cum_profit.png"

        title_str = filename_prefix.replace('_', ' ').title()
        plt.title(f"Stock Price vs. Cum. Profit ({title_str})")
        plt.tight_layout()
        # plt.show() # Replaced with savefig
        plt.savefig(save_path)
        plt.close(fig) # Close the specific figure
        return str(save_path)

    def compute_profit(self,
                       price_series: pd.Series,
                       preds: pd.Series) -> pd.Series:
        """
        Given:
          price_series: full pd.Series of actual prices (indexed by date)
          preds:        predicted next-day prices, a pd.Series aligned by date
        Returns:
          profit_t = (p_t - p_{t-1}) if pred_t > p_{t-1},
                     (p_{t-1} - p_t) otherwise,
          as a pd.Series indexed by the same dates as preds.
        """
        # align last-day prices to each prediction date
        last_prices = price_series.shift(-1).reindex(preds.index)
        actuals     = price_series.reindex(preds.index)

        profit = np.where(
            preds.values > last_prices.values,
            actuals.values - last_prices.values,   # long
            last_prices.values - actuals.values    # short
        )

        return pd.Series(profit, index=preds.index, name="profit")

    def predict(self, series_data: pd.Series) -> pd.Series:
        """
        Predicts profits for the given series data.
        This method is designed to be called by the Comparison class.
        It assumes the model is already trained or will be trained/loaded by evaluate.
        """
        preds, _ = self.evaluate(series_data)
        profit_series = self.compute_profit(series_data, preds)
        return profit_series

class Seq2SeqLSTMForecasterTrainer:
    def __init__(
        self,
        seq_len: int = 9,
        tgt_len: int = 3,
        hidden_size: int = 64,
        enc_layers: int = 1,
        dec_layers: int = 1,
        dropout: float = 0.0,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: torch.device = None,
        checkpoint_dir: Path = None
    ):
        self.seq_len = seq_len
        self.tgt_len = tgt_len
        self.batch_size = batch_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Seq2SeqLSTMForecaster(
            input_size=1,
            hidden_size=hidden_size,
            enc_layers=enc_layers,
            dec_layers=dec_layers,
            dropout=dropout
        ).to(self.device)
        self.optim = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.loss_history = []

        # Checkpoint setup
        if checkpoint_dir is None:
            here = Path(__file__).resolve().parent
            checkpoint_dir = here.parent / "checkpoints" / "seq2seq_lstm"
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.checkpoint_dir / f"model_seq{seq_len}_tgt{tgt_len}_hidden{hidden_size}_enc{enc_layers}_dec{dec_layers}_drop{dropout}_lr{lr}_batch{batch_size}.pt"

    @staticmethod
    def load_series(ticker: str, data_dir: Path = None) -> pd.Series:
        if data_dir is None:
            here = Path(__file__).resolve().parent
            data_dir = here.parent / 'data' / 'processed_data'
        filepath = data_dir / f"{ticker}_processed.csv"
        if not filepath.exists():
            raise FileNotFoundError(f"Cannot find {filepath}")
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        return df

    def _make_loader(self, series: pd.Series):
        ds = Seq2SeqDataset(series, src_len=self.seq_len, tgt_len=self.tgt_len)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True), ds

    def train(self, series: pd.Series, epochs: int = 50) -> None:
        loader, dataset = self._make_loader(series)
        self.loss_history.clear()

        if self.load_checkpoint():
            print("✅ Model loaded from checkpoint, skipping training.")
            return

        for epoch in range(1, epochs + 1):
            total = 0.0
            self.model.train()
            for Xb, Yb in loader:
                Xb, Yb = Xb.to(self.device), Yb.to(self.device)
                self.optim.zero_grad()
                pred = self.model(Xb, self.tgt_len, teacher_forcing_data=Yb)
                loss = self.loss_fn(pred, Yb)
                loss.backward()
                self.optim.step()
                total += loss.item() * Xb.size(0)
            avg = total / len(dataset)
            self.loss_history.append(avg)
            print(f"Epoch {epoch}/{epochs} — Loss: {avg:.6f}")
        print("✅ Training complete")
        self.save_checkpoint()

    def retrain(self, series: pd.Series, epochs: int = 50) -> None:
        """Forces retraining even if a checkpoint exists."""
        loader, dataset = self._make_loader(series)
        self.loss_history.clear()

        print(f"🔥 Starting forced retraining for {epochs} epochs...")
        for epoch in range(1, epochs + 1):
            total = 0.0
            self.model.train()
            for Xb, Yb in loader:
                Xb, Yb = Xb.to(self.device), Yb.to(self.device)
                self.optim.zero_grad()
                pred = self.model(Xb, self.tgt_len, teacher_forcing_data=Yb)
                loss = self.loss_fn(pred, Yb)
                loss.backward()
                self.optim.step()
                total += loss.item() * Xb.size(0)
            avg = total / len(dataset)
            self.loss_history.append(avg)
            print(f"Epoch {epoch}/{epochs} — Loss: {avg:.6f}")
        print("✅ Retraining complete")
        self.save_checkpoint()

    def save_checkpoint(self):
        print(f"💾 Saving checkpoint to {self.checkpoint_path}")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optim.state_dict(),
            'loss_history': self.loss_history,
        }, self.checkpoint_path)

    def load_checkpoint(self) -> bool:
        if self.checkpoint_path.exists():
            print(f"💾 Loading checkpoint from {self.checkpoint_path}")
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optim.load_state_dict(checkpoint['optimizer_state_dict'])
            self.loss_history = checkpoint.get('loss_history', [])
            print("✅ Checkpoint loaded")
            return True
        return False

    def evaluate(self, series: pd.Series):
        ds = Seq2SeqDataset(series, src_len=self.seq_len, tgt_len=self.tgt_len)
        loader = DataLoader(ds, batch_size=1, shuffle=False)
        preds, actuals, dates = [], [], []
        self.model.eval()
        with torch.no_grad():
            for i, (Xb, Yb) in enumerate(loader):
                Xb = Xb.to(self.device)
                p = self.model(Xb, self.tgt_len).cpu().numpy().reshape(-1)
                preds.append(p)
                actuals.append(Yb.cpu().numpy().reshape(-1))
                dates.append(series.index[self.seq_len + i : self.seq_len + i + self.tgt_len])
        # Build DataFrames
        preds_df = pd.DataFrame(preds, index=[d[0] for d in dates],
                                columns=[f"t+{i+1}" for i in range(self.tgt_len)])
        actuals_df = pd.DataFrame(actuals, index=[d[0] for d in dates],
                                  columns=[f"t+{i+1}" for i in range(self.tgt_len)])
        return preds_df, actuals_df

    def plot_loss(self):
        plt.figure()
        plt.plot(range(1, len(self.loss_history) + 1), self.loss_history)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss vs Epoch")
        plt.tight_layout()
        plt.show()

    def plot_predictions(self, preds: pd.DataFrame, actuals: pd.DataFrame):
        plt.figure()
        for i in range(self.tgt_len):
            plt.plot(actuals.index, actuals.iloc[:, i], label=f"Actual t+{i+1}")
            plt.plot(preds.index, preds.iloc[:, i], label=f"Predicted t+{i+1}")
        plt.xlabel("Date")
        plt.ylabel("Value")
        plt.title("Seq2Seq Predictions vs Actuals")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_profit_basic_strategy(self, profit_series: pd.Series):
        """
        Plots daily profit and cumulative profit from the LSTM predictions.
        
        Args:
            profit_series: pd.Series of per-day profit indexed by date.
        """
        cum_profit = profit_series.cumsum()

        plt.figure()
        plt.plot(profit_series.index, profit_series.values, label="Daily Profit")
        plt.plot(cum_profit.index,     cum_profit.values,     label="Cumulative Profit")
        plt.axhline(0, linestyle="--", linewidth=1)
        plt.xlabel("Date")
        plt.ylabel("Profit")
        plt.title("LSTM Strategy Profit")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_predicted_change(self,
                              price_series: pd.Series,
                              preds: pd.Series):
        """
        Plots the model's predicted change:
          Δhat_t = hat_p_t - p_{t-1}
        for each date t in preds.index.
        """
        last_prices     = price_series.shift(-1).reindex(preds.index)
        predicted_diff  = preds - last_prices

        plt.figure()
        plt.plot(predicted_diff.index, predicted_diff.values)
        plt.axhline(0, linestyle='--')
        plt.xlabel("Date")
        plt.ylabel("Predicted Change")
        plt.title("LSTM Predicted Next-Day Change vs. Last-Day Price")
        plt.tight_layout()
        plt.show()

    def plot_price_vs_cum_profit(self, price_series: pd.Series, profit_series: pd.Series, filename_prefix: str) -> str:
        """
        Plots the stock price (left axis) and the cumulative profit (right axis)
        on the same time axis, with different colors and legends.
        Saves the plot to a file and returns the path.
        """
        cum_profit    = profit_series.cumsum()
        aligned_price = price_series.reindex(cum_profit.index)

        fig, ax = plt.subplots(figsize=(14, 10)) # Create figure and axes
        ax.plot(aligned_price.index,
                aligned_price.values,
                color="tab:blue",
                label="Stock Price")
        ax.plot(cum_profit.index, # Plot cumulative profit on the same axis
                cum_profit.values,
                color="tab:orange",
                label="Cumulative Profit")
        ax.set_xlabel("Date")
        ax.set_ylabel("Value") # Use a single ylabel
        # ax1.tick_params(axis="y", labelcolor="tab:blue")

        # ax2 = ax1.twinx()
        # ax2.plot(cum_profit.index,
        #         cum_profit.values,
        #         color="tab:orange",
        #         label="Cumulative Profit")
        # ax2.set_ylabel("Cumulative Profit", color="tab:orange")
        # ax2.tick_params(axis="y", labelcolor="tab:orange")

        # combine legends from both axes # Simplify legend
        # lines_1, labels_1 = ax1.get_legend_handles_labels()
        # lines_2, labels_2 = ax2.get_legend_handles_labels()
        # ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")
        ax.legend(loc="upper left")

        # Construct save path
        plots_dir = Path(__file__).resolve().parent.parent / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        safe_filename_prefix = "".join(c if c.isalnum() or c in ['_', '-'] else '_' for c in filename_prefix)
        save_path = plots_dir / f"{safe_filename_prefix}_price_vs_cum_profit.png"

        title_str = filename_prefix.replace('_', ' ').title()
        plt.title(f"Stock Price vs. Cum. Profit ({title_str})")
        plt.tight_layout()
        # plt.show() # Replaced with savefig
        plt.savefig(save_path)
        plt.close(fig) # Close the specific figure
        return str(save_path)

    def compute_profit(self,
                       price_series: pd.Series,
                       preds: pd.Series) -> pd.Series:
        """
        Given:
          price_series: full pd.Series of actual prices (indexed by date)
          preds:        predicted next-day prices, a pd.Series aligned by date
        Returns:
          profit_t = (p_t - p_{t-1}) if pred_t > p_{t-1},
                     (p_{t-1} - p_t) otherwise,
          as a pd.Series indexed by the same dates as preds.
        """
        # align last-day prices to each prediction date
        last_prices = price_series.shift(-1).reindex(preds.index)
        actuals     = price_series.reindex(preds.index)

        profit = np.where(
            preds.values > last_prices.values,
            actuals.values - last_prices.values,   # long
            last_prices.values - actuals.values    # short
        )

        return pd.Series(profit, index=preds.index, name="profit")

    def predict(self, series_data: pd.Series) -> pd.Series:
        """
        Predicts profits for the given series data, using t+1 forecast for profit calculation.
        This method is designed to be called by the Comparison class.
        It assumes the model is already trained or will be trained/loaded by evaluate.
        """
        preds_df, _ = self.evaluate(series_data) # evaluate returns DataFrames
        
        # Use only the t+1 predictions for compute_profit, as it expects a Series
        if 't+1' not in preds_df.columns:
            series_name_for_warning = series_data.name if hasattr(series_data, 'name') else 'Unnamed Series'
            print(f"Warning: 't+1' column not found in Seq2Seq predictions for {series_name_for_warning}. Returning empty profit series.")
            return pd.Series(dtype=float, name="profit")
            
        preds_t_plus_1 = preds_df['t+1']
        
        profit_series = self.compute_profit(series_data, preds_t_plus_1)
        return profit_series

class AttentionLSTMForecasterTrainer:
    def __init__(
        self,
        seq_len: int = 9,
        hidden_size: int = 50,
        num_layers: int = 1,
        dropout: float = 0.0,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: torch.device = None,
        checkpoint_dir: Path = None
    ):
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AttentionLSTMForecaster(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        ).to(self.device)
        self.optim = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.loss_history = []

        # Checkpoint setup
        if checkpoint_dir is None:
            here = Path(__file__).resolve().parent
            checkpoint_dir = here.parent / "checkpoints" / "attention_lstm"
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # Simplified checkpoint name for attention, assuming num_layers is main differentiator other than seq/hidden/lr/batch
        self.checkpoint_path = self.checkpoint_dir / f"model_seq{seq_len}_hidden{hidden_size}_layers{num_layers}_drop{dropout}_lr{lr}_batch{batch_size}.pt"

    @staticmethod
    def load_series(ticker: str, data_dir: Path = None) -> pd.Series:
        if data_dir is None:
            here = Path(__file__).resolve().parent
            data_dir = here.parent / 'data' / 'processed_data'
        filepath = data_dir / f"{ticker}_processed.csv"
        if not filepath.exists():
            raise FileNotFoundError(f"Cannot find {filepath}")
        return pd.read_csv(filepath, index_col=0, parse_dates=True)

    def _make_loader(self, series: pd.Series):
        ds = SequenceDataset(series, seq_len=self.seq_len)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True), ds

    def train(self, series: pd.Series, epochs: int = 100) -> None:
        loader, dataset = self._make_loader(series)
        self.loss_history.clear()

        if self.load_checkpoint():
            print("✅ Model loaded from checkpoint, skipping training.")
            return

        for epoch in range(1, epochs + 1):
            total = 0.0
            self.model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                self.optim.zero_grad()
                pred = self.model(Xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optim.step()
                total += loss.item() * Xb.size(0)
            avg = total / len(dataset)
            self.loss_history.append(avg)
            print(f"Epoch {epoch}/{epochs} — Loss: {avg:.6f}")
        print("✅ Training complete")
        self.save_checkpoint()

    def retrain(self, series: pd.Series, epochs: int = 100) -> None:
        """Forces retraining even if a checkpoint exists."""
        loader, dataset = self._make_loader(series)
        self.loss_history.clear()

        print(f"🔥 Starting forced retraining for {epochs} epochs...")
        for epoch in range(1, epochs + 1):
            total = 0.0
            self.model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                self.optim.zero_grad()
                pred = self.model(Xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optim.step()
                total += loss.item() * Xb.size(0)
            avg = total / len(dataset)
            self.loss_history.append(avg)
            print(f"Epoch {epoch}/{epochs} — Loss: {avg:.6f}")
        print("✅ Retraining complete")
        self.save_checkpoint()

    def save_checkpoint(self):
        print(f"💾 Saving checkpoint to {self.checkpoint_path}")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optim.state_dict(),
            'loss_history': self.loss_history,
        }, self.checkpoint_path)

    def load_checkpoint(self) -> bool:
        if self.checkpoint_path.exists():
            print(f"💾 Loading checkpoint from {self.checkpoint_path}")
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optim.load_state_dict(checkpoint['optimizer_state_dict'])
            self.loss_history = checkpoint.get('loss_history', [])
            print("✅ Checkpoint loaded")
            return True
        return False

    def evaluate(self, series: pd.Series):
        loader = DataLoader(SequenceDataset(series, seq_len=self.seq_len), batch_size=1, shuffle=False)
        preds, actuals, dates = [], [], []
        self.model.eval()
        with torch.no_grad():
            for i, (Xb, yb) in enumerate(loader):
                Xb = Xb.to(self.device)
                p = self.model(Xb).cpu().item()
                preds.append(p)
                actuals.append(yb.item())
                dates.append(series.index[self.seq_len + i])
        return pd.Series(preds, index=dates, name="predicted"), pd.Series(actuals, index=dates, name="actual")

    def plot_loss(self):
        plt.figure()
        plt.plot(range(1, len(self.loss_history) + 1), self.loss_history)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss vs Epoch")
        plt.tight_layout()
        plt.show()

    def plot_predictions(self, preds: pd.Series, actuals: pd.Series):
        plt.figure()
        plt.plot(actuals, label="Actual")
        plt.plot(preds, label="Predicted")
        plt.xlabel("Date")
        plt.ylabel("Value")
        plt.title("Predictions vs Actuals")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_profit_basic_strategy(self, profit_series: pd.Series):
        """
        Plots daily profit and cumulative profit from the LSTM predictions.
        
        Args:
            profit_series: pd.Series of per-day profit indexed by date.
        """
        cum_profit = profit_series.cumsum()

        plt.figure()
        plt.plot(profit_series.index, profit_series.values, label="Daily Profit")
        plt.plot(cum_profit.index,     cum_profit.values,     label="Cumulative Profit")
        plt.axhline(0, linestyle="--", linewidth=1)
        plt.xlabel("Date")
        plt.ylabel("Profit")
        plt.title("LSTM Strategy Profit")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_predicted_change(self,
                              price_series: pd.Series,
                              preds: pd.Series):
        """
        Plots the model's predicted change:
          Δhat_t = hat_p_t - p_{t-1}
        for each date t in preds.index.
        """
        last_prices     = price_series.shift(-1).reindex(preds.index)
        predicted_diff  = preds - last_prices

        plt.figure()
        plt.plot(predicted_diff.index, predicted_diff.values)
        plt.axhline(0, linestyle='--')
        plt.xlabel("Date")
        plt.ylabel("Predicted Change")
        plt.title("LSTM Predicted Next-Day Change vs. Last-Day Price")
        plt.tight_layout()
        plt.show()

    def plot_price_vs_cum_profit(self, price_series: pd.Series, profit_series: pd.Series, filename_prefix: str) -> str:
        """
        Plots the stock price (left axis) and the cumulative profit (right axis)
        on the same time axis, with different colors and legends.
        Saves the plot to a file and returns the path.
        """
        cum_profit    = profit_series.cumsum()
        aligned_price = price_series.reindex(cum_profit.index)

        fig, ax = plt.subplots(figsize=(14, 10)) # Create figure and axes
        ax.plot(aligned_price.index,
                aligned_price.values,
                color="tab:blue",
                label="Stock Price")
        ax.plot(cum_profit.index, # Plot cumulative profit on the same axis
                cum_profit.values,
                color="tab:orange",
                label="Cumulative Profit")
        ax.set_xlabel("Date")
        ax.set_ylabel("Value") # Use a single ylabel
        # ax1.tick_params(axis="y", labelcolor="tab:blue")

        # ax2 = ax1.twinx()
        # ax2.plot(cum_profit.index,
        #         cum_profit.values,
        #         color="tab:orange",
        #         label="Cumulative Profit")
        # ax2.set_ylabel("Cumulative Profit", color="tab:orange")
        # ax2.tick_params(axis="y", labelcolor="tab:orange")

        # combine legends from both axes # Simplify legend
        # lines_1, labels_1 = ax1.get_legend_handles_labels()
        # lines_2, labels_2 = ax2.get_legend_handles_labels()
        # ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")
        ax.legend(loc="upper left")

        # Construct save path
        plots_dir = Path(__file__).resolve().parent.parent / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        safe_filename_prefix = "".join(c if c.isalnum() or c in ['_', '-'] else '_' for c in filename_prefix)
        save_path = plots_dir / f"{safe_filename_prefix}_price_vs_cum_profit.png"

        title_str = filename_prefix.replace('_', ' ').title()
        plt.title(f"Stock Price vs. Cum. Profit ({title_str})")
        plt.tight_layout()
        # plt.show() # Replaced with savefig
        plt.savefig(save_path)
        plt.close(fig) # Close the specific figure
        return str(save_path)

    def compute_profit(self,
                       price_series: pd.Series,
                       preds: pd.Series) -> pd.Series:
        """
        Given:
          price_series: full pd.Series of actual prices (indexed by date)
          preds:        predicted next-day prices, a pd.Series aligned by date
        Returns:
          profit_t = (p_t - p_{t-1}) if pred_t > p_{t-1},
                     (p_{t-1} - p_t) otherwise,
          as a pd.Series indexed by the same dates as preds.
        """
        # align last-day prices to each prediction date
        last_prices = price_series.shift(-1).reindex(preds.index)
        actuals     = price_series.reindex(preds.index)

        profit = np.where(
            preds.values > last_prices.values,
            actuals.values - last_prices.values,   # long
            last_prices.values - actuals.values    # short
        )

        return pd.Series(profit, index=preds.index, name="profit")

    def predict(self, series_data: pd.Series) -> pd.Series:
        """
        Predicts profits for the given series data.
        This method is designed to be called by the Comparison class.
        It assumes the model is already trained or will be trained/loaded by evaluate.
        """
        preds, _ = self.evaluate(series_data)
        profit_series = self.compute_profit(series_data, preds)
        return profit_series

class Examples:
    def simple_forecaster_example():
        series = SimpleLSTMForecasterTrainer.load_series("A")['Close'].dropna()
        print(series[0:5])

        # 2) Train LSTM
        trainer = SimpleLSTMForecasterTrainer(seq_len=9, hidden_size=50, lr=1e-3, batch_size=32)
        trainer.train(series, epochs=50)

        # 3) Evaluate & compute profit
        preds, actuals    = trainer.evaluate(series)
        profit_series     = trainer.compute_profit(series, preds)

        # 4) Plot results
        trainer.plot_profit_basic_strategy(profit_series)
        trainer.plot_predicted_change(series, preds)

        trainer.plot_price_vs_cum_profit(series, profit_series, "Simple LSTM")

    def stacked_forecaster_example():
        series = StackedLSTMForecasterTrainer.load_series("A")['Close'].dropna()
        print(series[0:5])

        # 2) Train LSTM
        trainer = StackedLSTMForecasterTrainer(seq_len=9, hidden_size=50, num_layers=3, dropout=0.2)
        trainer.train(series, epochs=50)

        # 3) Evaluate & compute profit
        preds, actuals    = trainer.evaluate(series)
        profit_series     = trainer.compute_profit(series, preds)

        # 4) Plot results
        trainer.plot_profit_basic_strategy(profit_series)
        trainer.plot_predicted_change(series, preds)

        trainer.plot_price_vs_cum_profit(series, profit_series, "Stacked LSTM")
    
    def bidirectional_forecaster_example():
        series = BidirectionalLSTMForecasterTrainer.load_series("A")['Close'].dropna()
        print(series[0:5])

        # 2) Train LSTM
        trainer = BidirectionalLSTMForecasterTrainer(seq_len=9, hidden_size=50, num_layers=1, dropout=0.0)
        trainer.train(series, epochs=50)

        # 3) Evaluate & compute profit
        preds, actuals    = trainer.evaluate(series)
        profit_series     = trainer.compute_profit(series, preds)

        # 4) Plot results
        trainer.plot_profit_basic_strategy(profit_series)
        trainer.plot_predicted_change(series, preds)

        trainer.plot_price_vs_cum_profit(series, profit_series, "Bidirectional LSTM")

    def seq2seq_forecaster_example():
        series = Seq2SeqLSTMForecasterTrainer.load_series("A")['Close'].dropna()
        print(series[0:5])

        # 2) Train LSTM
        trainer = Seq2SeqLSTMForecasterTrainer(seq_len=9, tgt_len=3, hidden_size=64, enc_layers=1, dec_layers=1, dropout=0.0)
        trainer.train(series, epochs=50)

        # 3) Evaluate & compute profit
        preds_df, actuals_df = trainer.evaluate(series)

        # 4) Plot results
        trainer.plot_predictions(preds_df, actuals_df)

    def attention_forecaster_example():
        series = AttentionLSTMForecasterTrainer.load_series("A")['Close'].dropna()
        print(series[0:5])

        # 2) Train LSTM
        trainer = AttentionLSTMForecasterTrainer(seq_len=9, hidden_size=50, num_layers=1, dropout=0.0)
        trainer.train(series, epochs=50)

        # 3) Evaluate & compute profit
        preds, actuals    = trainer.evaluate(series)
        profit_series     = trainer.compute_profit(series, preds)

        # 4) Plot results
        trainer.plot_profit_basic_strategy(profit_series)
        trainer.plot_predicted_change(series, preds)

        trainer.plot_price_vs_cum_profit(series, profit_series, "Attention LSTM")

class Comparison:
    def __init__(self, series_list, model_list, model_names=None, series_names=None):
        """
        Initializes the Comparison class.

        Args:
            series_list (list): A list of time series data. Each element is expected
                                to be in a format that the provided models' 
                                predict() method can process.
            model_list (list): A list of trained model objects. Each model must have a
                               predict(series_data) method that returns a sequence
                               (list or 1D NumPy array) of profit values for that series.
            model_names (list, optional): A list of names for the models. If None,
                                          models will be named "Model 1", "Model 2", etc.
                                          Defaults to None.
            series_names (list, optional): A list of names for the series. If None,
                                           series will be named "Series 1", "Series 2", etc.
                                           Defaults to None.
        """
        if not isinstance(series_list, list) or not isinstance(model_list, list):
            raise TypeError("series_list and model_list must be lists.")

        self.series_list = series_list
        self.model_list = model_list

        if model_names:
            if not isinstance(model_names, list) or len(model_names) != len(self.model_list):
                raise ValueError("model_names must be a list of the same length as model_list.")
            self.model_names = model_names
        else:
            self.model_names = [f"Model {i+1}" for i in range(len(self.model_list))]

        if series_names:
            if not isinstance(series_names, list) or len(series_names) != len(self.series_list):
                raise ValueError("series_names must be a list of the same length as series_list.")
            self.series_names = series_names
        else:
            self.series_names = [f"Series {i+1}" for i in range(len(self.series_list))]

    def _get_profits_for_model_series(self, model, series_data, model_name, series_name):
        """
        Internal helper to get profits from a model for a series and handle errors.
        Assumes model.predict(series_data) returns a sequence of profits.
        """
        if not hasattr(model, 'predict'):
            print(f"Warning: Model '{model_name}' does not have a 'predict' method. Skipping for series '{series_name}'.")
            return None

        try:
            profit_sequence = model.predict(series_data)

            if not (isinstance(profit_sequence, (list, tuple)) or
                    (hasattr(profit_sequence, 'shape') and hasattr(profit_sequence, 'ndim') and profit_sequence.ndim == 1)):
                print(f"Warning: predict() for model '{model_name}' on series '{series_name}' "
                      f"did not return a 1D sequence of profits. Got: {type(profit_sequence)}. Skipping.")
                return None
            
            if len(profit_sequence) == 0:
                print(f"Warning: predict() for model '{model_name}' on series '{series_name}' "
                      f"returned an empty profit sequence. Skipping.")
                return None

            return np.asarray(profit_sequence) # Ensure it's a numpy array
        except Exception as e:
            print(f"Error during model '{model_name}'.predict() on series '{series_name}': {e}. Skipping.")
            return None

    def plot_average_profit_comparison(self):
        """
        Generates and displays a chart comparing models' running average profits 
        over time for each series.

        For each series, a subplot is created. In each subplot, lines represent 
        different models, showing their running average profit over the time steps 
        of the series.

        Returns:
            matplotlib.figure.Figure: The figure object containing the plots.
        """
        num_series = len(self.series_list)
        num_models = len(self.model_list)

        if num_series == 0:
            print("No series provided to plot.")
            return None
        if num_models == 0:
            print("No models provided to plot.")
            return None

        fig, axes = plt.subplots(num_series, 1, figsize=(12, 6 * num_series), squeeze=False)

        for i, series_data in enumerate(self.series_list):
            ax = axes[i, 0] # Get the specific axis for this subplot
            current_series_name = self.series_names[i]
            ax.set_title(f"Model Average Profit Comparison on {current_series_name}")
            ax.set_xlabel("Time Step")
            ax.set_ylabel("Running Average Profit")

            plotted_anything_on_axis = False
            for j, model in enumerate(self.model_list):
                model_name = self.model_names[j]

                profits_at_each_step = self._get_profits_for_model_series(model, series_data, model_name, current_series_name)

                if profits_at_each_step is not None and len(profits_at_each_step) > 0:
                    time_steps = np.arange(1, len(profits_at_each_step) + 1)
                    cumulative_profits = np.cumsum(profits_at_each_step)
                    running_average_profits = cumulative_profits / time_steps
                    
                    ax.plot(time_steps, running_average_profits, label=model_name)
                    plotted_anything_on_axis = True
            
            if plotted_anything_on_axis:
                ax.legend()
            else:
                ax.text(0.5, 0.5, "No data to plot for this series.", 
                        horizontalalignment='center', verticalalignment='center', 
                        transform=ax.transAxes)
            ax.grid(True)

        plt.tight_layout()
        plt.show()
        
        return fig

if __name__ == "__main__":
    # 1. Determine data_dir for processed data
    here = Path(__file__).resolve().parent
    data_dir = here.parent / "data" / "processed_data"

    # 2. Get all available tickers
    all_ticker_files = list(data_dir.glob("*_processed.csv"))
    all_tickers = sorted([f.stem.replace("_processed", "") for f in all_ticker_files])

    if not all_tickers:
        print("No processed ticker data found in {data_dir}. Exiting.")
        # import sys; sys.exit() # Consider exiting if no data

    # 3. Select 3 random tickers (or fewer if not enough)
    num_to_select = min(3, len(all_tickers))
    
    if num_to_select < 1:
        print("Not enough tickers to run comparison (need at least 1). Exiting.")
        # import sys; sys.exit()
    else:
        selected_tickers = random.sample(all_tickers, num_to_select)
        print(f"Selected tickers for comparison: {selected_tickers}")

        # 4. Load series data for these tickers
        comparison_series_list = []
        series_names = []
        for ticker in selected_tickers:
            try:
                df = SimpleLSTMForecasterTrainer.load_series(ticker, data_dir=data_dir)
                if 'Close' in df.columns:
                    series = df['Close'].dropna()
                    if not series.empty:
                        comparison_series_list.append(series)
                        series_names.append(ticker)
                    else:
                        print(f"Warning: 'Close' series for {ticker} is empty after dropna. Skipping.")
                else:
                    print(f"Warning: 'Close' column not found for {ticker}. Skipping.")
            except FileNotFoundError:
                print(f"Warning: Data file for ticker {ticker} not found. Skipping.")
            except Exception as e:
                print(f"Warning: Error loading series for {ticker}: {e}. Skipping.")
        
        if not comparison_series_list:
            print("No valid series data loaded for comparison. Exiting.")
            # import sys; sys.exit()
        elif len(comparison_series_list) < num_to_select:
             print(f"Warning: Could only load {len(comparison_series_list)} out of {num_to_select} initially selected tickers.")

        if comparison_series_list: # Proceed only if at least one series was loaded

            simple_trainer = SimpleLSTMForecasterTrainer(seq_len=9, hidden_size=50, lr=1e-3, batch_size=32)
            stacked_trainer = StackedLSTMForecasterTrainer(seq_len=9, hidden_size=50, num_layers=3, dropout=0.2, lr=1e-3, batch_size=32)
            bidir_trainer = BidirectionalLSTMForecasterTrainer(seq_len=9, hidden_size=50, num_layers=1, dropout=0.0, lr=1e-3, batch_size=32)
            seq2seq_trainer = Seq2SeqLSTMForecasterTrainer(seq_len=9, tgt_len=3, hidden_size=64, enc_layers=1, dec_layers=1, dropout=0.0, lr=1e-3, batch_size=32)
            attention_trainer = AttentionLSTMForecasterTrainer(seq_len=9, hidden_size=50, num_layers=1, dropout=0.0, lr=1e-3, batch_size=32)

            master_model_list = [
                simple_trainer,
                stacked_trainer,
                bidir_trainer,
                seq2seq_trainer,
                attention_trainer
            ]
            model_display_names = [
                "Simple LSTM",
                "Stacked LSTM",
                "Bidirectional LSTM",
                "Seq2Seq LSTM (t+1 profit)",
                "Attention LSTM"
            ]

            # 6. Create Comparison object and plot
            print("Initializing Comparison class...")
            comparator = Comparison(
                series_list=comparison_series_list,
                model_list=master_model_list,
                series_names=series_names, # Use the names of successfully loaded series
                model_names=model_display_names
            )

            print("Plotting average profit comparison...")
            comparator.plot_average_profit_comparison()
            
            print("Comparison script finished.")
        else:
            print("No series data available to proceed with comparison. Exiting.")