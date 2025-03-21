import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from statsmodels.tsa.stattools import grangercausalitytests
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

class CorrelationModel:
    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters
        self.pca = PCA(n_components=2)
        self.lstm = self._build_lstm()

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

    def _build_lstm(self):
        """Build LSTM model for time series forecasting."""
        model = Sequential([
            LSTM(50, activation='relu', input_shape=(10, 1), return_sequences=True),
            LSTM(50, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def forecast_prices(self, stock_data):
        """Forecast future prices using LSTM."""
        X = np.array([stock_data[-10:].values.reshape(10, 1)])  # Last 10 days
        return self.lstm.predict(X)