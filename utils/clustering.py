#!/usr/bin/env python3

"""
clustering.py: Three modes:
  1. evaluate: Run k=2..max_k, compute and save inertia & silhouette, plot curves.
  2. label: Given a specific k, generate cluster assignments and save to CSV.
  3. plot: Given a k, reduce to 2D via PCA and scatter-plot tickers colored by cluster.

All outputs (CSVs, PNGs) are written to an `output/` directory at the project root.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import argparse


def load_data():
    script_dir = Path(__file__).resolve().parent  # utils/
    data_dir = script_dir.parent / 'data' / 'processed_data'
    filepath = data_dir / 'correlation_matrix.csv'
    if not filepath.exists():
        raise FileNotFoundError(f'Cannot find correlation matrix at {filepath}')
    return pd.read_csv(filepath, index_col=0)


def get_output_dir():
    script_dir = Path(__file__).resolve().parent  # utils/
    project_root = script_dir.parent
    out_dir = project_root / 'output'
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def evaluate_clusters(max_k: int = 40):
    """
    Compute inertia and silhouette for k=2..max_k, save CSV and plots to output/.
    """
    corr_df = load_data()
    features = corr_df.values
    n_assets = features.shape[0]
    max_k = min(max_k, n_assets - 1)

    results = []
    print(f'Evaluating k from 2 to {max_k}...')
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42)
        labels = km.fit_predict(features)
        inertia = km.inertia_
        sil = silhouette_score(features, labels)
        results.append((k, inertia, sil))
        print(f'k={k:2d} | inertia={inertia:.2f} | silhouette={sil:.4f}')

    results_df = pd.DataFrame(results, columns=['k', 'inertia', 'silhouette'])
    out_dir = get_output_dir()

    # Save CSV
    eval_csv = out_dir / 'cluster_analysis.csv'
    results_df.to_csv(eval_csv, index=False)
    print(f'Saved evaluation CSV to {eval_csv}')

    # Inertia plot
    plt.figure()
    plt.plot(results_df['k'], results_df['inertia'], marker='o')
    plt.title('Inertia vs k')
    plt.xlabel('Number of clusters k')
    plt.ylabel('Inertia')
    plt.grid(True)
    inertia_plot = out_dir / 'inertia_plot.png'
    plt.savefig(inertia_plot)
    plt.close()
    print(f'Saved inertia plot to {inertia_plot}')

    # Silhouette plot
    plt.figure()
    plt.plot(results_df['k'], results_df['silhouette'], marker='o')
    plt.title('Silhouette Score vs k')
    plt.xlabel('Number of clusters k')
    plt.ylabel('Silhouette Score')
    plt.grid(True)
    sil_plot = out_dir / 'silhouette_plot.png'
    plt.savefig(sil_plot)
    plt.close()
    print(f'Saved silhouette plot to {sil_plot}')


def generate_labels(k: int):
    """
    Cluster with specified k, and save ticker-to-cluster CSV in output/.
    """
    corr_df = load_data()
    features = corr_df.values
    tickers = corr_df.index.tolist()

    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(features)
    clusters_df = pd.DataFrame({'ticker': tickers, 'cluster': labels})

    out_dir = get_output_dir()
    labels_csv = out_dir / f'cluster_labels_k{k}.csv'
    clusters_df.to_csv(labels_csv, index=False)
    print(f'Saved cluster labels CSV to {labels_csv}')

def norm(series):
    series = pd.Series(series)
    n = len(series)
    simulated = series.copy()
    d = 5
    for s in range(0, n - d, d):
        rng = np.random.default_rng()
        e = s + d
        f = series.iloc[e-1]
        temp = series.iloc[s] - f
        if temp < 0:
            rand = rng.integers(0, 101)
            if rand < 15:
                m2 = rng.uniform(0.7, 1.5)
                simulated.iloc[e-1] = f - (temp*m2)
            elif rand < 16:
                m2 = rng.uniform(0.3, 0.6)
    return simulated

def plot_clusters(k: int, annotate: bool = False):
    """
    Reduce features to 2D via PCA, run KMeans(k), and scatter-plot tickers colored by cluster;
    save PNG to output/.
    """
    corr_df = load_data()
    features = corr_df.values
    tickers = corr_df.index.tolist()

    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(features)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(features)

    plt.figure(figsize=(10, 8))
    plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap='tab20', s=20)
    plt.title(f'PCA Cluster Visualization (k={k})')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.grid(True)
    if annotate:
        for i, ticker in enumerate(tickers):
            plt.annotate(ticker, (coords[i, 0], coords[i, 1]), fontsize=6, alpha=0.7)

    out_dir = get_output_dir()
    scatter_plot = out_dir / f'cluster_scatter_k{k}.png'
    plt.savefig(scatter_plot, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved cluster scatter plot to {scatter_plot}')


def main():
    parser = argparse.ArgumentParser(description='Cluster evaluation, labeling, and plotting')
    sub = parser.add_subparsers(dest='command', required=True)

    eval_p = sub.add_parser('evaluate', help='Run k-range evaluation and plotting')
    eval_p.add_argument('--max_k', type=int, default=40, help='Maximum number of clusters to evaluate')

    label_p = sub.add_parser('label', help='Generate cluster labels for a given k')
    label_p.add_argument('k', type=int, help='Cluster count to use for labeling')

    plot_p = sub.add_parser('plot', help='Scatter-plot clusters for a given k')
    plot_p.add_argument('k', type=int, help='Cluster count for visualization')
    plot_p.add_argument('--annotate', action='store_true', help='Annotate points with ticker symbols')

    args = parser.parse_args()
    if args.command == 'evaluate':
        evaluate_clusters(max_k=args.max_k)
    elif args.command == 'label':
        generate_labels(k=args.k)
    elif args.command == 'plot':
        plot_clusters(k=args.k, annotate=args.annotate)


if __name__ == '__main__':
    main()