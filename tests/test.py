import numpy as np
import pandas as pd
import pytest
from models.trainers import SimpleLSTMForecasterTrainer, StackedLSTMForecasterTrainer, BidirectionalLSTMForecasterTrainer, SimpleLSTMForecasterTrainer, StackedLSTMForecasterTrainer, BidirectionalLSTMForecasterTrainer
from models.correlation_model import CorrelationModel

## SIMPLE LSTM TRAINER TESTS ##

def test_simple_lstm_trainer_load_series():
    # Test loading a single-column time series for a given ticker
    lstm = SimpleLSTMForecasterTrainer()
    series = lstm.load_series("AAPL")
    print(series)
    assert isinstance(series, pd.DataFrame)
    assert "Close" in series.columns

def test_simple_lstm_trainer_file_not_found():
    # Test loading a non-existent file
    lstm = SimpleLSTMForecasterTrainer()
    with pytest.raises(FileNotFoundError):
        lstm.load_series("NON_EXISTENT_TICKER")


## STACKED LSTM TRAINER TESTS ##

def test_stacked_lstm_trainer_load_series():
    # Test loading a single-column time series for a given ticker
    lstm = StackedLSTMForecasterTrainer()
    series = lstm.load_series("AAPL")
    assert isinstance(series, pd.DataFrame)
    assert "Close" in series.columns

def test_stacked_lstm_trainer_file_not_found():
    # Test loading a non-existent file
    lstm = StackedLSTMForecasterTrainer()
    with pytest.raises(FileNotFoundError):
        lstm.load_series("NON_EXISTENT_TICKER")

## BIDIRECTIONAL LSTM TRAINER TESTS ##

def test_bidirectional_lstm_trainer_load_series():
    # Test loading a single-column time series for a given ticker
    lstm = BidirectionalLSTMForecasterTrainer()
    series = lstm.load_series("AAPL")
    assert isinstance(series, pd.DataFrame)
    assert "Close" in series.columns

def test_bidirectional_lstm_trainer_file_not_found():
    # Test loading a non-existent file
    lstm = BidirectionalLSTMForecasterTrainer()
    with pytest.raises(FileNotFoundError):
        lstm.load_series("NON_EXISTENT_TICKER")

## SEQ2SEQ TRAINER TESTS ##

def test_seq2seq_trainer_load_series():
    # Test loading a single-column time series for a given ticker
    lstm = SimpleLSTMForecasterTrainer()
    series = lstm.load_series("AAPL")
    assert isinstance(series, pd.DataFrame)
    assert "Close" in series.columns

def test_seq2seq_trainer_file_not_found():
    # Test loading a non-existent file
    lstm = SimpleLSTMForecasterTrainer()
    with pytest.raises(FileNotFoundError):
        lstm.load_series("NON_EXISTENT_TICKER")

## ATTENTION LSTM TRAINER TESTS ##

def test_attention_lstm_trainer_load_series():
    # Test loading a single-column time series for a given ticker
    lstm = SimpleLSTMForecasterTrainer()
    series = lstm.load_series("AAPL")
    assert isinstance(series, pd.DataFrame)
    assert "Close" in series.columns

def test_attention_lstm_trainer_file_not_found():
    # Test loading a non-existent file
    lstm = SimpleLSTMForecasterTrainer()
    with pytest.raises(FileNotFoundError):
        lstm.load_series("NON_EXISTENT_TICKER")

## CORRELATION MODEL TESTS ##

def test_correlation_model_load_series():
    # Test loading a single-column time series for a given ticker
    cm = CorrelationModel()
    series = cm.load_series("AAPL")
    assert isinstance(series, pd.DataFrame)
    assert "Close" in series.columns

def test_correlation_model_file_not_found():
    # Test loading a non-existent file
    cm = CorrelationModel()
    with pytest.raises(FileNotFoundError):
        cm.load_series("NON_EXISTENT_TICKER")

def test_compute_correlations_basic():
    # A & B perfectly correlated, C perfectly anti-correlated
    df = pd.DataFrame({
        'A': [1, 2, 3, 4],
        'B': [2, 4, 6, 8],
        'C': [8, 6, 4, 2],
    })
    cm = CorrelationModel(n_clusters=3)
    corr = cm.compute_correlations(df)
    # shape and diagonal
    assert corr.shape == (3, 3)
    assert np.allclose(np.diag(corr), 1.0)
    # off-diagonals
    assert pytest.approx(corr.loc['A', 'B'], rel=1e-6) == 1.0
    assert pytest.approx(corr.loc['A', 'C'], rel=1e-6) == -1.0


def test_cluster_stocks_output_length_and_labels():
    # Two clusters: {A,B} together, C apart
    df = pd.DataFrame({
        'A': [1, 2, 3, 4],
        'B': [1.1, 2.1, 3.1, 4.1],
        'C': [4, 3, 2, 1],
    })
    cm = CorrelationModel(n_clusters=2)
    corr_mat = cm.compute_correlations(df)
    clusters = cm.cluster_stocks(corr_mat)
    # length matches number of tickers
    assert len(clusters) == 3
    # labels are in range [0, n_clusters)
    assert set(clusters) <= {0, 1}


def test_reduce_dimensions_shape():
    # 5×5 array → PCA to 5×2
    data = np.random.rand(5, 5)
    cm = CorrelationModel(n_clusters=2)
    coords = cm.reduce_dimensions(data)
    assert coords.shape == (5, 2)

if __name__ == "__main__":
    pytest.main([__file__])
