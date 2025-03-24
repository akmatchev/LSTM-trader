import numpy as np

class TradingSignalModel:
    def __init__(self, correlation_model, sentiment_model):
        self.correlation_model = correlation_model
        self.sentiment_model = sentiment_model
        # RL setup with q learning
        self.actions = ['long', 'short', 'hold']
        self.q_table = {}  # State-action value table
        self.alpha = 0.1  # Learning rate
        self.gamma = 0.9  # Discount factor
        self.epsilon = 0.1  # Exploration rate

    def _get_state(self, corr, sentiment):
        """Discretize state for Q-learning."""
        return (round(corr, 1), round(sentiment, 1))

    def generate_signals(self, stock_data, sentiment_data):
        """Generate trading signals with RL optimization."""
        corr_matrix = self.correlation_model.compute_correlations(stock_data)
        sentiments, probs = self.sentiment_model.classify_sentiment(sentiment_data['text'].tolist())
        sentiment_scores = self.sentiment_model.score_sentiment(sentiments, probs)

        signals = {}
        for i, stock in enumerate(stock_data.columns):
            corr = corr_matrix[stock].mean()
            sentiment = sentiment_scores[i]
            state = self._get_state(corr, sentiment)

            if state not in self.q_table:
                self.q_table[state] = {a: 0 for a in self.actions}

            if np.random.random() < self.epsilon:
                action = np.random.choice(self.actions)
            else:
                action = max(self.q_table[state], key=self.q_table[state].get)

            signals[stock] = action
        return signals

    def update_q_table(self, state, action, reward, next_state):
        """Update Q-table based on backtest feedback."""
        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0 for a in self.actions}
        current_q = self.q_table[state][action]
        max_next_q = max(self.q_table[next_state].values())
        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
        self.q_table[state][action] = new_q

# Guys we need to integrate this with backtest.py by passing rewards (daily returns?) back to update_q_table