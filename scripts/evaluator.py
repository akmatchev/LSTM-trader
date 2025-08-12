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
        # Train only on the first 80% of the series (oldest portion)
        if len(series) > 0:
            split_idx = int(len(series) * 0.8)
            series = series.iloc[:split_idx]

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
    test_frac: float = 0.2,
) -> Dict[int, float]:
    """Return per-cluster MSE on the *last* test_frac of each series."""
    losses: Dict[int, float] = {}
    warmup = getattr(trainer, "seq_len", 1)

    for cluster_id, ticker in ticker_map.items():
        df = load_data(ticker)
        if price_col not in df.columns:
            raise KeyError(f"Column '{price_col}' not found in {ticker}_processed.csv")
        full = df[price_col].dropna()

        n = len(full)
        split_idx = int(n * (1 - test_frac))
        if split_idx <= warmup:
            continue
        test_input = full.iloc[split_idx - warmup:]
        preds, actuals = trainer.evaluate(test_input)
        test_start = full.index[split_idx]
        preds   = preds[preds.index >= test_start]
        actuals = actuals[actuals.index >= test_start]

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
            hidden_size=64,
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

def evaluate_directional_accuracy(trainer, ticker_map, price_col="Close", test_frac=0.2):
    """
    Return per-cluster directional accuracy of *trainer* on the tickers in *ticker_map*.
    """
    accuracies: Dict[int, float] = {}

    for cid, ticker in ticker_map.items():
        df = load_data(ticker)
        series = df[price_col].dropna()
        n = len(series)
        split_idx = int(n * (1 - test_frac))
        full_series = series
        if hasattr(trainer, "load_checkpoint"):
            trainer.load_checkpoint()
        preds, actuals = trainer.evaluate(full_series)
        test_dates = full_series.index[split_idx:]
        preds_test = preds.reindex(test_dates).dropna()
        actuals_test = actuals.reindex(test_dates).dropna()
        yesterday = full_series.shift(1).reindex(preds_test.index)
        pred_up = preds_test > yesterday
        actual_up = actuals_test > yesterday
        accuracies[cid] = float((pred_up == actual_up).mean())

    return accuracies

def run_train_and_eval():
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

def run_directional_accuracy_eval(model_name: str):
    """
    Instantiate the specified model, load cluster mapping, and
    compute & save directional accuracy per cluster.
    """
    set_all_seeds(42)
    labels_df       = load_cluster_csv()
    eval_ticker_map = sample_one_per_cluster(labels_df, seed=69)

    if model_name == "simple":
        trainer = SimpleLSTMForecasterTrainer(
            seq_len=9, hidden_size=64,
            lr=1e-3, batch_size=32
        )
    elif model_name == "stacked":
        trainer = StackedLSTMForecasterTrainer(
            seq_len=9, hidden_size=64, num_layers=3, dropout=0.2,
            lr=1e-3, batch_size=32
        )
    elif model_name == "bidirectional":
        trainer = BidirectionalLSTMForecasterTrainer(
            seq_len=9, hidden_size=64, num_layers=3, dropout=0.2,
            lr=1e-3, batch_size=32
        )
    elif model_name == "seq2seq":
        trainer = Seq2SeqLSTMForecasterTrainer(
            seq_len=9, tgt_len=3, hidden_size=64,
            enc_layers=1, dec_layers=1, dropout=0.0,
            lr=1e-3, batch_size=32
        )
    elif model_name == "attention":
        trainer = AttentionLSTMForecasterTrainer(
            seq_len=9, hidden_size=64, num_layers=3, dropout=0.2,
            lr=1e-3, batch_size=32
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    if hasattr(trainer, "load_checkpoint"):
        print("here")
        trainer.load_checkpoint()

    accuracies = evaluate_directional_accuracy(
        trainer, eval_ticker_map, price_col="Close"
    )
    print(f"Directional accuracies for {model_name}: {accuracies}")

    # save results
    out_dir = Path(__file__).resolve().parent.parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    acc_df = pd.DataFrame(
        list(accuracies.items()),
        columns=["cluster", "accuracy"]
    )
    acc_df.to_csv(
        out_dir / f"{model_name}_directional_accuracy.csv",
        index=False
    )
    print(f"Saved directional accuracy to {out_dir / f'{model_name}_directional_accuracy.csv'}")

def run_all_models_directional_accuracy():
    """
    Sample one ticker per cluster, evaluate directional accuracy
    for every model, and save a combined CSV of cluster accuracies
    plus an average row per model.
    """
    labels_df  = load_cluster_csv()
    eval_map = sample_one_per_cluster(labels_df, seed=123)
    trainers = {
        "simple": SimpleLSTMForecasterTrainer(seq_len=9, hidden_size=64, lr=1e-3, batch_size=32),
        "stacked": StackedLSTMForecasterTrainer(seq_len=9, hidden_size=64, num_layers=3, dropout=0.2, lr=1e-3, batch_size=32),
        "bidirectional": BidirectionalLSTMForecasterTrainer(seq_len=9, hidden_size=64, num_layers=3, dropout=0.2, lr=1e-3, batch_size=32),
        "seq2seq": Seq2SeqLSTMForecasterTrainer(seq_len=9, tgt_len=3, hidden_size=64, enc_layers=1, dec_layers=1, dropout=0.0, lr=1e-3, batch_size=32),
        "attention": AttentionLSTMForecasterTrainer(seq_len=9, hidden_size=64, num_layers=3, dropout=0.2, lr=1e-3, batch_size=32),
    }
    all_results: Dict[str, Dict[int, float]] = {}
    for name, trainer in trainers.items():
        if hasattr(trainer, "load_checkpoint"):
            trainer.load_checkpoint()
        acc = evaluate_directional_accuracy(trainer, eval_map, price_col="Close")
        all_results[name] = acc
        print(f"[{name}] directional accuracy:", acc)

    df = pd.DataFrame(all_results).sort_index()
    df.loc["avg"] = df.mean()

    out_dir = Path(__file__).resolve().parent.parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "all_models_directional_accuracy.csv"
    df.to_csv(out_file, index_label="cluster")
    print("Saved combined directional accuracies to", out_file)

def update_all_models_directional_accuracy():
    """
    Update the CSV of all models' directional accuracies.
    """
    model_files = {
        "simple":  "simple_directional_accuracy.csv",
        "stacked": "stacked_directional_accuracy.csv",
        "bidirectional": "bidirectional_directional_accuracy.csv",
        "seq2seq": "seq2seq_directional_accuracy.csv",
        "attention": "attention_directional_accuracy.csv",
    }
    dfs = []
    for name, fname in model_files.items():
        path = Path(__file__).resolve().parent.parent / "output" / fname
        df = pd.read_csv(path).rename(columns={"accuracy": name})
        dfs.append(df)
    df_all = dfs[0]
    for df in dfs[1:]:
        df_all = df_all.merge(df, on="cluster")
    model_cols = list(model_files.keys())
    df_all["average"] = df_all[model_cols].mean(axis=1)
    out_path = Path(__file__).resolve().parent.parent / "output" / "all_models_directional_accuracy.csv"
    df_all.to_csv(out_path, index=False)
    print(f"Updated all_models_directional_accuracy.csv at {out_path}")
    

if __name__ == "__main__":
    run_train_and_eval()
    # run_directional_accuracy_eval("stacked")
    # make the parser
    # parser = argparse.ArgumentParser(description="Evaluate LSTM models.")
    # parser.add_argument("--all", action="store_true",
    #                 help="Run directional eval for all models and save combined CSV")
    # args = parser.parse_args()
    # if args.all:
    #     run_all_models_directional_accuracy()
    # else:
    #     # run_directional_accuracy_eval("simple")
    #     # run_directional_accuracy_eval("stacked")
    #     # run_directional_accuracy_eval("bidirectional")
    #     # run_directional_accuracy_eval("attention")
    #     run_directional_accuracy_eval("seq2seq")
    # update_all_models_directional_accuracy()
    