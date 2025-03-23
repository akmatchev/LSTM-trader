import pytest

class TestModels:

    def test_compute_correlations(self, stock_data, correlation_model):
        corr_matrix = correlation_model.compute_correlations(stock_data)
        assert corr_matrix.shape == (2, 2)

    def test_classify_sentiment(self, sentiment_data, sentiment_model):
        sentiments = sentiment_model.classify_sentiment(sentiment_data['text'].tolist())
        assert len(sentiments) == 2