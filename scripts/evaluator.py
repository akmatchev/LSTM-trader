from __future__ import annotations

import argparse
import random
from pathlib import Path
import time
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from typing import Dict
from pathlib import Path

from models.trainers import (
    SimpleLSTMForecasterTrainer,
    StackedLSTMForecasterTrainer,
    BidirectionalLSTMForecasterTrainer,
    Seq2SeqLSTMForecasterTrainer,
    AttentionLSTMForecasterTrainer,
)

def set_all_seeds(seed: int) -> None:
    """Make results deterministic across `random`, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_data(ticker: str) -> pd.DataFrame:
    """Load the data for a given ticker."""
    script_dir = Path(__file__).resolve().parent  # scripts/
    data_dir = script_dir.parent / 'data' / 'processed_data'
    filepath = data_dir / f'{ticker}_processed.csv'
    if not filepath.exists():
        raise FileNotFoundError(f'Cannot find data at {filepath}')
    return pd.read_csv(filepath, index_col=0, parse_dates=True)

def load_cluster_csv() -> pd.DataFrame:
    """Load the cluster CSV and return columns `ticker`, `cluster`."""
    script_dir = Path(__file__).resolve().parent
    filepath   = script_dir.parent / "output" / "cluster_labels_k11.csv"

    if not filepath.exists():
        raise FileNotFoundError(f"Cannot find data at {filepath}")
    df = pd.read_csv(filepath)
    return df

def sample_one_per_cluster(
    labels: pd.DataFrame,
    seed: int | None = None,
    ticker_col: str = "ticker",
    cluster_col: str = "cluster",
) -> Dict[int, str]:
    rng = np.random.default_rng(seed)
    if ticker_col not in labels.columns or cluster_col not in labels.columns:
        raise KeyError(f"DataFrame must contain '{ticker_col}' and '{cluster_col}' columns")

    # group by cluster
    sampled = (
        labels.groupby(cluster_col, group_keys=False)
        .apply(lambda g: g.sample(n=1, random_state=rng))
        .reset_index(drop=True)
    )
    return dict(zip(sampled[cluster_col], sampled[ticker_col]))

def train_trainer_on_series(
    trainer,
    ticker_map: Dict[int, str],
    epochs: int = 25,
    checkpoint: bool = True,
    price_col: str = "Close",
) -> None:
    """
    Sequentially fine-tune *trainer* on every ticker in *ticker_map*.
    """
    # Try restoring previous weights so training is cumulative
    if checkpoint and hasattr(trainer, "load_checkpoint"):
        _ = trainer.load_checkpoint()

    for cluster_id, ticker in ticker_map.items():
        df = load_data(ticker)
        if price_col not in df.columns:
            raise KeyError(
                f"Column '{price_col}' not found in {ticker}_processed.csv"
            )
        series = df[price_col].dropna()

        print(
            f"\n[Cluster {cluster_id:02d}] "
            f"training on {ticker} ({len(series)} points) …"
        )
        trainer.retrain(series, epochs=epochs)
        if checkpoint and hasattr(trainer, "save_checkpoint"):
            trainer.save_checkpoint()

def mse(preds: pd.Series | pd.DataFrame, actuals: pd.Series | pd.DataFrame) -> float:
    """Mean‑squared error."""
    return ((preds - actuals) ** 2).to_numpy().mean()


def evaluate_trainer_on_series(
    trainer,
    ticker_map: Dict[int, str],
    price_col: str = "Close",
) -> Dict[int, float]:
    """Return per‑cluster MSE of *trainer* on the tickers in *ticker_map*."""
    losses: Dict[int, float] = {}
    for cluster_id, ticker in ticker_map.items():
        df = load_data(ticker)
        if price_col not in df.columns:
            raise KeyError(
                f"Column '{price_col}' not found in {ticker}_processed.csv"
            )
        series = df[price_col].dropna()
        preds, actuals = trainer.evaluate(series)
        losses[cluster_id] = mse(preds, actuals)
    return losses

def train_and_evaluate(model_name: str):
    set_all_seeds(42)
    labels_df   = load_cluster_csv()
    ticker_map  = sample_one_per_cluster(labels_df, seed=42)

    if model_name == "stacked":
        trainer = StackedLSTMForecasterTrainer(
            seq_len=9,
            hidden_size=64,
            num_layers=3,
            dropout=0.2,
            lr=1e-3,
            batch_size=32,
        )
    elif model_name == "bidirectional":
        trainer = BidirectionalLSTMForecasterTrainer(
            seq_len=9,
            hidden_size=64,
            num_layers=3,
            dropout=0.2,
            lr=1e-3,
            batch_size=32,
        )
    elif model_name == "attention":
        trainer = AttentionLSTMForecasterTrainer(
            seq_len=9,
            hidden_size=64,
            num_layers=3,
            dropout=0.2,
            lr=1e-3,
            batch_size=32,
        )
    elif model_name == "seq2seq":
        trainer = Seq2SeqLSTMForecasterTrainer(
            seq_len=9,
            hidden_size=64,
            dropout=0.2,
            lr=1e-3,
            batch_size=32,
        )
    elif model_name == "simple":
        trainer = SimpleLSTMForecasterTrainer(
            seq_len=9,
            hidden_size=50,
            lr=1e-3,
            batch_size=32,
        )

    epochs = 50
    if (model_name == "bidirectional"):
        epochs = 25
    start_time = time.time()
    train_trainer_on_series(
        trainer,
        ticker_map,
        epochs=epochs,
        checkpoint=True,
        price_col="Close",
    )
    end_time = time.time()
    elapsed_training_time = end_time - start_time

    eval_ticker_map = sample_one_per_cluster(labels_df, seed=69)
    # load trainer from checkpoint
    if hasattr(trainer, "load_checkpoint"):
        print(trainer.load_checkpoint())
    eval_start_time = time.time()
    losses = evaluate_trainer_on_series(
        trainer,
        eval_ticker_map,
        price_col="Close",
    )
    eval_end_time = time.time()
    elapsed_eval_time = eval_end_time - eval_start_time
    print(f"Losses: {losses}")
    print(f"Elapsed training time: {elapsed_training_time:.2f} seconds")
    print(f"Elapsed evaluation time: {elapsed_eval_time:.2f} seconds")

    # save to csv file
    out_dir = Path(__file__).resolve().parent.parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{model_name}_losses.csv"
    losses_df = pd.DataFrame(list(losses.items()), columns=["cluster", "loss"])
    losses_df.to_csv(out_file, index=False)
    print(f"Saved losses to {out_file}")

    # save the training and eval times
    times_df = pd.DataFrame(
        {"model": [model_name], "training_time": [elapsed_training_time], "eval_time": [elapsed_eval_time]}
    )
    times_file = out_dir / f"{model_name}_times.csv"
    times_df.to_csv(times_file, index=False)
    print(f"Saved training and eval times to {times_file}")


if __name__ == "__main__":
 
    parser = argparse.ArgumentParser(description="Train and evaluate LSTM models.")
    parser.add_argument(
        "--model",
        type=str,
        choices=["stacked", "bidirectional", "attention", "seq2seq", "simple"],
        required=True,
        help="Type of LSTM model to train.",
    )
    args = parser.parse_args()
    train_and_evaluate(args.model)