import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
from pathlib import Path

class SimpleLSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=1):
        super(SimpleLSTMForecaster, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        h0 = torch.zeros(1, x.size(0), 50).to(x.device)
        c0 = torch.zeros(1, x.size(0), 50).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

class StackedLSTMForecaster(nn.Module):
    """
    A multi-layer LSTM with dropout between layers, feeding final hidden state to a linear head.
    """
    def __init__(self, input_size=1, hidden_size=50, num_layers=3, dropout=0.2):
        super(StackedLSTMForecaster, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: [batch, seq_len, input_size]
        out, _ = self.lstm(x)
        # take last timestep
        last = out[:, -1, :]
        return self.fc(last)


class BidirectionalLSTMForecaster(nn.Module):
    """
    A bidirectional LSTM to capture past and future context, merging both directions.
    """
    def __init__(self, input_size=1, hidden_size=50, num_layers=1, dropout=0.0):
        super(BidirectionalLSTMForecaster, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        # hidden_size*2 because of bidirectional
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        # x: [batch, seq_len, input_size]
        out, _ = self.lstm(x)
        last = out[:, -1, :]  # [batch, hidden_size*2]
        return self.fc(last)


class Seq2SeqLSTMForecaster(nn.Module):
    """
    An encoder-decoder LSTM for flexible forecast horizons.
    The decoder uses teacher forcing if targets provided, else auto-regressive.
    """
    def __init__(
        self,
        input_size=1,
        hidden_size=64,
        enc_layers=1,
        dec_layers=1,
        dropout=0.0
    ):
        super(Seq2SeqLSTMForecaster, self).__init__()
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=enc_layers,
            batch_first=True,
            dropout=dropout
        )
        self.decoder = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=dec_layers,
            batch_first=True,
            dropout=dropout
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, src, tgt_len, teacher_forcing_data=None):
        # src: [batch, src_len, 1]
        batch_size = src.size(0)
        # Encode
        _, (hidden, cell) = self.encoder(src)
        # Prepare decoder input: start with last value of src
        decoder_input = src[:, -1:, :]
        outputs = []
        for t in range(tgt_len):
            out, (hidden, cell) = self.decoder(decoder_input, (hidden, cell))
            pred = self.fc(out[:, -1, :]).unsqueeze(1)
            outputs.append(pred)
            # decide next input
            if teacher_forcing_data is not None:
                decoder_input = teacher_forcing_data[:, t:t+1, :]
            else:
                decoder_input = pred
        return torch.cat(outputs, dim=1)  # [batch, tgt_len, 1]


class AttentionLSTMForecaster(nn.Module):
    """
    A single-layer LSTM followed by self-attention over all time steps,
    producing a context vector that's fed to a linear layer.
    """
    def __init__(self, input_size=1, hidden_size=50, num_layers=1, dropout=0.0):
        super(AttentionLSTMForecaster, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        # attention scoring
        self.attn = nn.Linear(hidden_size, 1)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: [batch, seq_len, input_size]
        out, _ = self.lstm(x)  # out: [batch, seq_len, hidden_size]
        # compute raw attention scores
        scores = self.attn(out).squeeze(-1)  # [batch, seq_len]
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # [batch, seq_len, 1]
        # weighted sum of all LSTM outputs
        context = torch.sum(weights * out, dim=1)  # [batch, hidden_size]
        return self.fc(context)  # [batch, 1]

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