import numpy as np
import pandas as pd
import pytest
from models.correlation_model import CorrelationModel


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
