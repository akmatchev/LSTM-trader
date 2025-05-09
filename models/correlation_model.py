import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import torch
import torch.nn as nn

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
        self.lstm = LSTMForecaster()
        # probably wont use gpu but we'll see
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.lstm.to(self.device)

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

    # def forecast_prices(self, stock_data):
    #     """Forecast future prices using LSTM."""
    #     if isinstance(stock_data, (pd.Series, pd.DataFrame)):
    #         data = stock_data.values[-10:]
    #     else:
    #         data = stock_data[-10:]
        
    #     data = data.reshape(-1, 1)
    #     X = torch.FloatTensor(data).unsqueeze(0).to(self.device)
        
    #     optimizer = torch.optim.Adam(self.lstm.parameters(), lr=0.01)
    #     loss_fn = nn.MSELoss()
    #     for _ in range(50):
    #         self.lstm.zero_grad()
    #         pred = self.lstm(X[:, :-1, :])
    #         loss = loss_fn(pred, X[:, -1:, :])
    #         loss.backward()
    #         optimizer.step()
        
    #     with torch.no_grad():
    #         forecast = self.lstm(X)
    #     return forecast.cpu().numpy().flatten()