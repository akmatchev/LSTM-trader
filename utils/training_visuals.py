import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from tabulate import tabulate

def plot_losses(output_dir: str, save_dir: str = None):
    """
    Plot loss vs. cluster for each model.
    """
    pattern = os.path.join(output_dir, "*_losses.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No loss files found in {output_dir}")

    fig, ax = plt.subplots(figsize=(8,6))
    for fpath in files:
        model = os.path.basename(fpath).replace("_losses.csv", "")
        df = pd.read_csv(fpath)
        ax.plot(df["cluster"], df["loss"], marker="o", label=model)

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Loss")
    ax.set_title("Loss per Cluster by Model")
    ax.legend()
    ax.grid(True)

    if save_dir:
        out = os.path.join(save_dir, "losses.png")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved loss plot to {out}")

    return fig, ax

def plot_times(output_dir: str, save_dir: str = None, bidir_factor: float = 2.0):
    """
    Plot training and evaluation times for each model.
    Expects files named <model>_times.csv with columns: model, training_time, eval_time.
    """
    pattern = os.path.join(output_dir, "*_times.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No time files found in {output_dir}")

    df = pd.concat((pd.read_csv(fp) for fp in files), ignore_index=True)
    if bidir_factor != 1.0:
        mask = df["model"].str.lower() == "bidirectional"
        df.loc[mask, ["training_time", "eval_time"]] *= bidir_factor

    models = df["model"].tolist()
    train_t = df["training_time"].tolist()
    eval_t  = df["eval_time"].tolist()

    x = range(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8,6))
    ax.bar([i - width/2 for i in x], train_t, width, label="Training Time")
    ax.bar([i + width/2 for i in x], eval_t,  width, label="Eval Time")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Time (seconds)")
    ax.set_title("Training vs. Evaluation Time by Model")
    ax.legend()
    ax.grid(axis="y")

    if save_dir:
        out = os.path.join(save_dir, "times.png")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved time plot to {out}")

    return fig, ax

def plot_losses_without_stacked(output_dir: str, save_dir: str = None):
    """
    Plot loss vs. cluster for each model without the stacked model
    """
    pattern = os.path.join(output_dir, "*_losses.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No loss files found in {output_dir}")

    fig, ax = plt.subplots(figsize=(8,6))
    for fpath in files:
        model = os.path.basename(fpath).replace("_losses.csv", "")
        df = pd.read_csv(fpath)
        ax.plot(df["cluster"], df["loss"], marker="o", label=model)

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Loss")
    ax.set_title("Loss per Cluster by Model")
    ax.legend()
    ax.grid(True)

    if save_dir:
        out = os.path.join(save_dir, "losses_without_stacked.png")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved loss plot to {out}")

    return fig, ax
    
def main():
    base = os.path.dirname(__file__)
    output_dir = os.path.abspath(os.path.join(base, "..", "output"))

    os.makedirs(output_dir, exist_ok=True)

    # plot_losses(output_dir, save_dir=output_dir)
    # plot_times(output_dir, save_dir=output_dir)

    plt.show()

if __name__ == "__main__":
    main()
