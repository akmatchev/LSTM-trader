import pytest
from models.correlation_model import CorrelationModel
from models.sentiment_model import EnhancedSentimentModel
from models.lstm_trainer import SimpleLSTMForecasterTrainer
import pandas as pd

@pytest.fixture
def stock_data():
    return pd.DataFrame({'A': [1, 2, 3], 'B': [2, 4, 6]})

@pytest.fixture
def sentiment_data():
    return pd.DataFrame({'text': ['Great earnings!', 'Terrible loss']})

@pytest.fixture
def LSTM_trainer():
    return SimpleLSTMForecasterTrainer(seq_len=3, hidden_size=10, lr=0.001, batch_size=2)

@pytest.fixture
def correlation_model():
    return CorrelationModel()

@pytest.fixture
def sentiment_model():
    return EnhancedSentimentModel()