class TradingSignalModel:
    def __init__(self, correlation_model, sentiment_model):
        self.correlation_model = correlation_model
        self.sentiment_model = sentiment_model

    def generate_signals(self, stock_data, sentiment_data):
        """Generate trading signals."""
        corr_matrix = self.correlation_model.compute_correlations(stock_data)
        sentiments = self.sentiment_model.classify_sentiment(sentiment_data['text'].tolist())
        sentiment_scores = self.sentiment_model.score_sentiment(sentiments)

        signals = {}
        for i, stock in enumerate(stock_data.columns):
            corr = corr_matrix[stock].mean()  # Average correlation with other stocks
            sentiment = sentiment_scores[i]
            if corr > 0.5 and sentiment > 0:
                signals[stock] = 'long'
            elif corr < -0.5 and sentiment < 0:
                signals[stock] = 'short'
            else:
                signals[stock] = 'hold'
        return signals