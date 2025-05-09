#!/usr/bin/env python3
import pandas as pd
import numpy as np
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
    
class LSTMTrainer:
    def __init__(self,
                 seq_len: int = 9,
                 hidden_size: int = 50,
                 lr: float = 1e-3,
                 batch_size: int = 32,
                 device: torch.device = None):
        self.seq_len     = seq_len
        self.batch_size  = batch_size
        self.device      = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model       = LSTMForecaster(input_size=1, hidden_size=hidden_size).to(self.device)
        self.optim       = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn     = torch.nn.MSELoss()
        self.loss_history = []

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
        last_prices = price_series.shift(1).reindex(preds.index)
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
        Plots the model’s predicted change:
          Δhat_t = hat_p_t - p_{t-1}
        for each date t in preds.index.
        """
        last_prices     = price_series.shift(1).reindex(preds.index)
        predicted_diff  = preds - last_prices

        plt.figure()
        plt.plot(predicted_diff.index, predicted_diff.values)
        plt.axhline(0, linestyle='--')
        plt.xlabel("Date")
        plt.ylabel("Predicted Change")
        plt.title("LSTM Predicted Next-Day Change vs. Last-Day Price")
        plt.tight_layout()
        plt.show()

    def plot_price_vs_cum_profit(self, price_series: pd.Series, profit_series: pd.Series):
        """
        Plots the stock price (left axis) and the cumulative profit (right axis)
        on the same time axis, with different colors and legends.
        """
        cum_profit    = profit_series.cumsum()
        aligned_price = price_series.reindex(cum_profit.index)

        plt.figure()
        ax1 = plt.gca()
        ax1.plot(aligned_price.index,
                aligned_price.values,
                color="tab:blue",
                label="Stock Price")
        ax1.set_xlabel("Date")
        ax1.set_ylabel("Price", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")

        ax2 = ax1.twinx()
        ax2.plot(cum_profit.index,
                cum_profit.values,
                color="tab:orange",
                label="Cumulative Profit")
        ax2.set_ylabel("Cumulative Profit", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")

        # combine legends from both axes
        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")

        plt.title("Stock Price vs. Cumulative Profit")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # 1) Load data
    series = LSTMTrainer.load_series("A")['Close'].dropna()
    print(series[0:5])

    # 2) Train LSTM
    trainer = LSTMTrainer(seq_len=9, hidden_size=50, lr=1e-3, batch_size=32)
    trainer.train(series, epochs=50)

    # 3) Evaluate & compute profit
    preds, actuals    = trainer.evaluate(series)
    profit_series     = trainer.compute_profit(series, preds)

    # 4) Plot results
    trainer.plot_profit(profit_series)
    trainer.plot_predicted_change(series, preds)

    trainer.plot_price_vs_cum_profit(series, profit_series)

