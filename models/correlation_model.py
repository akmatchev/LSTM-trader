import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

class CorrelationModel:
    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters
        self.pca = PCA(n_components=2)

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

    def forecast_prices(self, stock_data):
        """Forecast future prices using simple moving average and momentum."""
        if isinstance(stock_data, (pd.Series, pd.DataFrame)):
            data = stock_data.values[-10:]
        else:
            data = stock_data[-10:]
        moving_avg = np.mean(data)
        momentum = data[-1] - data[-2]
        forecast = moving_avg + momentum
        return np.array([[forecast]])