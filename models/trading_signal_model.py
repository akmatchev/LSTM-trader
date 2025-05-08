import numpy as np
import pandas as pd

class TradingSignalModel:
    def __init__(self, correlation_model, sentiment_model, corr_threshold=0.7, variant="full"):
        self.correlation_model = correlation_model
        self.sentiment_model = sentiment_model
        self.corr_threshold = corr_threshold
        self.actions = ['long', 'short', 'hold']
        self.q_table = {}
        self.alpha = 0.1 # learning rate
        self.gamma = 0.9 # discount factor
        self.epsilon = 0.1 # exploration rate
        self.time_horizons = ['intraday', 'daily', 'weekly', 'monthly']
        self.variant = variant # ablation variant

    def _get_state(self, corr, sentiment, time_horizon):
        """Discretize state for Q-learning, including time horizon."""
        if time_horizon not in self.time_horizons:
            time_horizon = 'daily'
        return (round(corr, 1), round(sentiment, 1), time_horizon)

    def generate_signals(self, stock_data, sentiment_data, time_horizon='daily'):
        """Generate trading signals with RL optimization, considering correlation and sentiment."""
        corr_matrix = self.correlation_model.compute_correlations(stock_data) if self.variant not in ['no_corr','static'] else pd.DataFrame(0, index=stock_data.columns, columns=stock_data.columns)

        if not sentiment_data.empty and self.variant not in ['no_sent', 'static']:
            texts = sentiment_data['text'].tolist()
            sentiments, probs = self.sentiment_model.classify_sentiment(texts)
            sentiment_scores = self.sentiment_model.score_sentiment(sentiments, probs)
        else:
            sentiment_scores = [0] * len(stock_data.columns)

        signals = {}
        for i, stock in enumerate(stock_data.columns):
            corr = corr_matrix[stock].mean()
            sentiment = sentiment_scores[i] if i < len(sentiment_scores) else 0
            state = self._get_state(corr, sentiment, time_horizon)

            if state not in self.q_table:
                self.q_table[state] = {a: 0 for a in self.actions}

            if np.random.random() < self.epsilon:
                action = np.random.choice(self.actions)
            else:
                action = max(self.q_table[state], key=self.q_table[state].get)

            if abs(corr) < self.corr_threshold:
                action = 'hold'
            elif sentiment > 0 and corr > self.corr_threshold and action != 'long':
                action = 'long'
            elif sentiment < 0 and corr < -self.corr_threshold and action != 'short':
                action = 'short'
            elif sentiment == 0 or (sentiment > 0 and corr < -self.corr_threshold) or (sentiment < 0 and corr > self.corr_threshold):
                action = 'hold'

            signals[stock] = action

        return signals

    def update_q_table(self, state, action, reward, next_state):
        # ensure both state and next_state exist
        if state not in self.q_table:
            self.q_table[state] = {a: 0 for a in self.actions}
        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0 for a in self.actions}

        current_q = self.q_table[state][action]
        max_next_q = max(self.q_table[next_state].values())
        new_q = current_q + self.alpha * (reward + self.gamma*max_next_q - current_q)
        self.q_table[state][action] = new_q