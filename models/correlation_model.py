import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
from pathlib import Path

class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=1):
        super(LSTMForecaster, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        h0 = torch.zeros(1, x.size(0), 50).to(x.device)
        c0 = torch.zeros(1, x.size(0), 50).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

class CorrelationModel:
    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters
        self.pca = PCA(n_components=2)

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
        return df

    def compute_correlations(self, stock_data):
        """Calculate Pearson correlation matrix."""
        return stock_data.corr()

    def cluster_stocks(self, correlation_matrix):
        """Cluster stocks based on correlations."""
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        clusters = kmeans.fit_predict(correlation_matrix)
        return clusters

    def reduce_dimensions(self, data):
        """Apply PCA for dimensionality reduction."""
        return self.pca.fit_transform(data)