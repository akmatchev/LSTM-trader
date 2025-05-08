import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from pathlib import Path
import matplotlib.cm as cm

def plot_correlation_heatmap(corr_matrix):
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
    plt.title('Stock Correlation Heatmap')
    plt.savefig('correlation_heatmap.png')

def plot_sentiment_trends(sentiment_scores, dates):
    plt.figure(figsize=(12, 6))
    plt.plot(dates, sentiment_scores, label='Sentiment Score')
    plt.title('Sentiment Trends Over Time')
    plt.legend()
    plt.savefig('sentiment_trends.png')

def plot_trading_signals(stock_data, signals):
    plt.figure(figsize=(12, 6))
    plt.plot(stock_data.index, stock_data, label='Price')
    for date, signal in signals.items():
        if signal == 'long':
            plt.axvline(date, color='g', linestyle='--')
        elif signal == 'short':
            plt.axvline(date, color='r', linestyle='--')
    plt.title('Trading Signals on Price Chart')
    plt.legend()
    plt.savefig('trading_signals.png')

def plot_trading_signals2(price_data, signals):
    """
    price_data : pd.Series or single-column pd.DataFrame of prices
    signals    : dict of {pd.Timestamp: 'long'|'short'|'hold'}
    """
    # if a DataFrame was passed, pull out its single column
    if isinstance(price_data, pd.DataFrame):
        if price_data.shape[1] == 1:
            series = price_data.iloc[:, 0]
        else:
            raise ValueError("plot_trading_signals expects a Series or a 1-column DataFrame")
    else:
        series = price_data

    plt.figure(figsize=(12, 6))
    plt.plot(series.index, series.values, label='Price')

    # Plot vertical lines only on dates that exist in the series
    for date, signal in signals.items():
        if date not in series.index:
            continue
        if signal == 'long':
            plt.axvline(date, color='g', linestyle='--', label='Long Signal')
        elif signal == 'short':
            plt.axvline(date, color='r', linestyle='--', label='Short Signal')

    # de-duplicate legend entries
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())

    plt.title('Trading Signals on Price Chart')
    plt.tight_layout()
    plt.savefig('trading_signals.png')
    plt.close()

def plot_pca_clusters(coords, clusters, labels=None):
    coords = pd.DataFrame(coords, columns=['PC1','PC2'])
    coords['cluster'] = clusters
    plt.figure(figsize=(7,6))
    cmap = cm.get_cmap('tab10')
    for cid in sorted(coords.cluster.unique()):
        subset = coords[coords.cluster==cid]
        plt.scatter(subset.PC1, subset.PC2, s=40, label=f'C{cid}', alpha=0.8, marker='o', color=cmap(cid))
    if labels is not None:
        for i,(x,y) in coords[['PC1','PC2']].iterrows():
            plt.text(x, y, labels[i], fontsize=8, alpha=0.7)
    plt.title('PCA Scatter of Stock Correlations')
    plt.legend()
    plt.tight_layout()

class DataVisualizer:
    def __init__(self, raw_data, processed_data=None):
        """
        raw_data: pd.DataFrame or dict[str, pd.DataFrame]
        processed_data: optional pd.DataFrame or dict[str, pd.DataFrame]
        """
        # Normalize to dicts
        if isinstance(raw_data, pd.DataFrame):
            self.raw = {'raw': raw_data}
        else:
            self.raw = raw_data

        if processed_data is None:
            self.proc = {}
        elif isinstance(processed_data, pd.DataFrame):
            self.proc = {'processed': processed_data}
        else:
            self.proc = processed_data

    def head(self, n=5):
        """Display first n rows of each dataset."""
        for name, df in self.raw.items():
            print(f"⏩ Head of raw[{name}]:")
            display(df.head(n))
        for name, df in self.proc.items():
            print(f"⏩ Head of proc[{name}]:")
            display(df.head(n))

    def tail(self, n=5):
        """Display last n rows of each dataset."""
        for name, df in self.raw.items():
            print(f"⏪ Tail of raw[{name}]:")
            display(df.tail(n))
        for name, df in self.proc.items():
            print(f"⏪ Tail of proc[{name}]:")
            display(df.tail(n))

    def describe(self):
        """Show summary statistics."""
        for name, df in self.raw.items():
            print(f"🔎 Summary of raw[{name}]:")
            display(df.describe())
        for name, df in self.proc.items():
            print(f"🔎 Summary of proc[{name}]:")
            display(df.describe())

    def plot_time_series(self, cols=None):
        """Plot price (or any numeric) columns over time."""
        for name, df in self.raw.items():
            df_to_plot = df if cols is None else df[cols]
            plt.figure(figsize=(10, 4))
            df_to_plot.plot(title=f"Time Series—raw[{name}]")
            plt.tight_layout()
            plt.show()

    def plot_returns(self):
        """If your processed data has a 'Daily_Return' column, plot it."""
        for name, df in self.proc.items():
            if 'Daily_Return' in df.columns:
                plt.figure(figsize=(10, 3))
                df['Daily_Return'].plot(title=f"Daily Returns—proc[{name}]")
                plt.axhline(0, color='k', lw=0.5)
                plt.tight_layout()
                plt.show()

    def plot_moving_averages(self):
        """Plot 50-day and 200-day MA if present."""
        for name, df in self.proc.items():
            mcols = [c for c in ['MA50','MA200'] if c in df.columns]
            if mcols:
                plt.figure(figsize=(10, 4))
                df[mcols].plot(title=f"Moving Averages—proc[{name}]")
                plt.tight_layout()
                plt.show()

    def plot_correlation_heatmap(self, df_corr):
        """
        Given a correlation matrix DataFrame, plot a seaborn heatmap.
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(df_corr, annot=True, cmap='coolwarm')
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Example usage
    project_root = Path(__file__).resolve().parent.parent
    raw_csv = project_root / "data" / "raw_data"      / "A.csv"
    proc_csv = project_root / "data" / "processed_data" / "A_processed.csv"
    raw_csv = pd.read_csv(raw_csv, index_col=0, parse_dates=True)
    proc_csv = pd.read_csv(proc_csv, index_col=0, parse_dates=True)
    visualizer = DataVisualizer(raw_data=raw_csv, processed_data=proc_csv)
    visualizer.head()
    visualizer.tail()
    visualizer.describe()
    visualizer.plot_returns()   