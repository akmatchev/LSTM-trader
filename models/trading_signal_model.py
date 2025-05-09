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

class CombinedSignalModel:
    """
    Rule-based signal generator combining correlation clusters, LSTM forecasts, and sentiment scores.
    """
    def __init__(self,
                 correlation_model,
                 sentiment_model,
                 forecast_model,
                 sentiment_threshold: float = 0.0,
                 forecast_threshold: float = 0.0):
        self.corr_model = correlation_model
        self.sent_model = sentiment_model
        self.forecast_model = forecast_model
        self.sent_thresh = sentiment_threshold
        self.fc_thresh = forecast_threshold

    def generate_signals(self,
                         stock_data: pd.DataFrame,
                         sentiment_df: pd.DataFrame,
                         strategy: str = 'cluster_diversified',
                         **kwargs) -> dict:
        """
        Generate trading signals using selected rule-based strategy.

        :param stock_data: DataFrame of historical prices (columns=tickers).
        :param sentiment_df: DataFrame of raw sentiment posts (with 'full_text').
        :param strategy: 'cluster_diversified' or 'sentiment_filter'.
        :return: dict mapping ticker -> 'long'|'short'|'hold'.
        """
        if strategy == 'cluster_diversified':
            return self._cluster_diversified(stock_data, sentiment_df)
        elif strategy == 'sentiment_filter':
            return self._sentiment_filter(stock_data, sentiment_df)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _aggregate_sentiment(self, sentiment_df: pd.DataFrame, tickers: list) -> pd.Series:
        # analyze and aggregate sentiment for each ticker
        analyzed = self.sent_model.analyze_reddit_data(sentiment_df, text_column='full_text')
        agg_df = self.sent_model.batch_analyze_tickers(analyzed, tickers)
        return agg_df.set_index('ticker')['avg_sentiment']

    def _compute_forecasts(self, stock_data: pd.DataFrame) -> pd.Series:
        # forecast next-day return for each ticker
        returns = {}
        for ticker in stock_data.columns:
            series = stock_data[ticker].dropna()
            if len(series) < 2:
                returns[ticker] = 0.0
                continue
            preds, _ = self.forecast_model.evaluate(series)
            last_close = series.iloc[-1]
            # assume preds index aligns next-day; use last prediction
            pred_price = preds.iloc[-1]
            returns[ticker] = (pred_price - last_close) / last_close
        return pd.Series(returns)

    def _cluster_diversified(self, stock_data: pd.DataFrame, sentiment_df: pd.DataFrame) -> dict:
        tickers = list(stock_data.columns)
        # 1) compute correlation clustering
        corr_mat = self.corr_model.compute_correlations(stock_data)
        clusters = self.corr_model.cluster_stocks(corr_mat)
        cluster_map = dict(zip(tickers, clusters))

        # 2) get signals ingredients
        sent_scores = self._aggregate_sentiment(sentiment_df, tickers)
        fc_returns = self._compute_forecasts(stock_data)

        # 3) for each cluster, pick best ticker by sent * forecast
        cluster_groups = {}
        for t, c in cluster_map.items():
            cluster_groups.setdefault(c, []).append(t)

        best_per_cluster = set()
        for c, group in cluster_groups.items():
            scores = {t: sent_scores.get(t, 0) * fc_returns.get(t, 0) for t in group}
            best = max(scores, key=scores.get)
            best_per_cluster.add(best)

        # 4) assign signals
        signals = {t: ('long' if t in best_per_cluster else 'hold') for t in tickers}
        return signals

    def _sentiment_filter(self, stock_data: pd.DataFrame, sentiment_df: pd.DataFrame) -> dict:
        tickers = list(stock_data.columns)
        sent_scores = self._aggregate_sentiment(sentiment_df, tickers)
        fc_returns = self._compute_forecasts(stock_data)

        signals = {}
        for t in tickers:
            s = sent_scores.get(t, 0)
            f = fc_returns.get(t, 0)
            if s > self.sent_thresh and f > self.fc_thresh:
                signals[t] = 'long'
            elif s < -self.sent_thresh and f < -self.fc_thresh:
                signals[t] = 'short'
            else:
                signals[t] = 'hold'
        return signals
