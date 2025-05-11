import pandas as pd
import numpy as np
from models.trading_signal_model import TradingSignalModel
from models.correlation_model import CorrelationModel
from models.sentiment_model import EnhancedSentimentModel

class Backtest:
    def __init__(self, stock_data, sentiment_data, initial_cash=10000, time_horizon='daily'):
        self.stock_data = self._resample_data(stock_data, time_horizon)
        self.sentiment_data = sentiment_data
        self.cash = initial_cash
        self.positions = {stock: 0 for stock in stock_data.columns}
        self.portfolio_value = pd.Series(index=self.stock_data.index, dtype=float)
        self.portfolio_value.iloc[0] = initial_cash
        self.trades = []
        self.time_horizon = time_horizon
        self.prev_states = {}

    def _resample_data(self, stock_data, time_horizon):
        """Resample stock data based on time horizon."""
        if time_horizon == 'intraday':
            return stock_data.resample('5min').last()
        elif time_horizon == 'weekly':
            return stock_data.resample('W').last()
        elif time_horizon == 'monthly':
            return stock_data.resample('M').last()
        return stock_data

    def run(self):
        """Run backtest over the data with specified time horizon."""
        corr_model = CorrelationModel()
        sent_model = EnhancedSentimentModel()
        trade_model = TradingSignalModel(corr_model, sent_model, variant='full')

        for i, date in enumerate(self.stock_data.index[1:], 1):
            daily_data = self.stock_data.loc[[date]]
            sentiment_slice = self.sentiment_data.iloc[:min(len(daily_data), len(self.sentiment_data))]
            signals = trade_model.generate_signals(daily_data, sentiment_slice, self.time_horizon)

            for stock, signal in signals.items():
                price = daily_data[stock].iloc[0]
                if pd.isna(price):
                    continue

                corr_matrix = corr_model.compute_correlations(self.stock_data.loc[:date])
                corr = corr_matrix[stock].mean() if stock in corr_matrix else 0
                sentiment = 0
                if not sentiment_slice.empty:
                    texts = sentiment_slice['text'].tolist()
                    sentiments, probs = sent_model.classify_sentiment(texts)
                    sentiment_scores = sent_model.score_sentiment(sentiments, probs)
                    sentiment = sentiment_scores[-1] if sentiment_scores else 0
                state = trade_model._get_state(corr, sentiment, self.time_horizon)

                if signal == 'long' and self.cash >= price:
                    shares = self.cash // price
                    cost = shares * price 
                    if self.cash >= cost:
                        self.positions[stock] += shares
                        self.cash -= cost
                        self.trades.append((date, stock, 'buy', shares, price))
                elif signal == 'short' and self.positions[stock] > 0:
                    shares = self.positions[stock]
                    revenue = shares * price
                    self.cash += revenue
                    self.positions[stock] = 0
                    self.trades.append((date, stock, 'sell', shares, price))

                self.portfolio_value.iloc[i] = self.cash + sum(
                    self.positions[stock] * daily_data[stock].iloc[0] 
                    for stock in self.positions if not pd.isna(daily_data[stock].iloc[0])
                )

                if i > 1 and stock in self.prev_states:
                    prev_value = self.portfolio_value.iloc[i-1]
                    curr_value = self.portfolio_value.iloc[i]
                    reward = (curr_value - prev_value) / prev_value if prev_value != 0 else 0
                    prev_state, prev_action = self.prev_states[stock]
                    trade_model.update_q_table(prev_state, prev_action, reward, state)

                self.prev_states[stock] = (state, signal)

    def performance_metrics(self):
        """Calculate key performance metrics."""
        returns = self.portfolio_value.pct_change().dropna()
        annualization_factor = {
            'intraday': 252 * 78,  # 78 5-min periods per day
            'daily': 252,
            'weekly': 52,
            'monthly': 12
        }.get(self.time_horizon, 252)

        sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(annualization_factor) if np.std(returns) != 0 else 0

        downside_returns = returns[returns < 0]
        sortino_ratio = np.mean(returns) / np.std(downside_returns) * np.sqrt(annualization_factor) if np.std(downside_returns) != 0 else 0

        max_drawdown = (self.portfolio_value / self.portfolio_value.cummax() - 1).min()

        return_percentage = (self.portfolio_value.iloc[-1] - self.cash) / self.cash * 100

        actual_corrs = self.stock_data.corr().mean()
        predicted_corrs = CorrelationModel().compute_correlations(self.stock_data).mean()
        rmse = np.sqrt(np.mean((actual_corrs - predicted_corrs) ** 2)) if not actual_corrs.empty else 0

        return {
            'Sharpe Ratio': sharpe_ratio,
            'Sortino Ratio': sortino_ratio,
            'Max Drawdown': max_drawdown,
            'Return Percentage': return_percentage,
            'Correlation RMSE': rmse,
            'Final Portfolio Value': self.portfolio_value.iloc[-1]
        }

if __name__ == "__main__":
    # example with dummy data
    dates = pd.date_range(start='2025-01-01', end='2025-01-10', freq='D')
    stock_data = pd.DataFrame({
        'AAPL': [150, 152, 151, 155, 157, 160, 158, 162, 165, 164],
        'TSLA': [200, 198, 195, 190, 188, 185, 182, 180, 178, 175],
        'MSFT': [300, 302, 305, 303, 306, 308, 310, 312, 315, 314],
        'GOOG': [120, 119, 118, 117, 116, 118, 120, 122, 121, 123]
    }, index=dates)

    sentiment_data = pd.DataFrame({
        'text': [
            'AAPL beats earnings!',
            'TSLA faces production delays',
            'MSFT announces new AI product',
            'GOOG under regulatory scrutiny',
            'Market loves AAPL today',
            'TSLA stock plummeting',
            'MSFT steady growth',
            'GOOG mixed reviews on ad policy',
            'AAPL soaring high',
            'TSLA CEO sparks controversy'
        ]
    })

    for horizon in ['daily', 'weekly']:
        backtest = Backtest(stock_data, sentiment_data, time_horizon=horizon)
        backtest.run()
        metrics = backtest.performance_metrics()
        print(f"{horizon} Metrics:", metrics)