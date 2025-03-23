import pytest
from models.correlation_model import CorrelationModel
from models.sentiment_model import SentimentModel
import pandas as pd

@pytest.fixture
def stock_data():
    return pd.DataFrame({'A': [1, 2, 3], 'B': [2, 4, 6]})

@pytest.fixture
def sentiment_data():
    return pd.DataFrame({'text': ['Great earnings!', 'Terrible loss']})

@pytest.fixture
def correlation_model():
    return CorrelationModel()

@pytest.fixture
def sentiment_model():
    return SentimentModel()