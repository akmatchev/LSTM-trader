import pandas as pd
import numpy as np
from models.trading_signal_model import TradingSignalModel
from models.correlation_model import CorrelationModel
from models.sentiment_model import SentimentModel

class Backtest:
    def __init__(self, stock_data, sentiment_data, initial_cash=10000, time_horizon='daily'):
        self.stock_data = stock_data.resample(time_horizon[0].upper()).last() if time_horizon != 'daily' else stock_data
        self.sentiment_data = sentiment_data
        self.cash = initial_cash
        self.positions = {stock: 0 for stock in stock_data.columns}
        self.portfolio_value = pd.Series(index=self.stock_data.index, dtype=float)
        self.portfolio_value.iloc[0] = initial_cash
        self.trades = []
        self.time_horizon = time_horizon

    def run(self):
        """Run backtest over the data with specified time horizon."""
        corr_model = CorrelationModel()
        sent_model = SentimentModel()
        trade_model = TradingSignalModel(corr_model, sent_model)

        for i, date in enumerate(self.stock_data.index):
            daily_data = self.stock_data.loc[[date]]
            sentiment_slice = self.sentiment_data.iloc[:min(len(daily_data), len(self.sentiment_data))]
            signals = trade_model.generate_signals(daily_data, sentiment_slice)

            for stock, signal in signals.items():
                price = daily_data[stock].iloc[0]
                if signal == 'long' and self.cash >= price:
                    shares = self.cash // price
                    self.positions[stock] += shares
                    self.cash -= shares * price
                    self.trades.append((date, stock, 'buy', shares, price))
                elif signal == 'short' and self.positions[stock] > 0:
                    shares = self.positions[stock]
                    self.cash += shares * price
                    self.positions[stock] = 0
                    self.trades.append((date, stock, 'sell', shares, price))

            self.portfolio_value.iloc[i] = self.cash + sum(
                self.positions[stock] * daily_data[stock].iloc[0] for stock in self.positions
            )

    def performance_metrics(self):
        """Calculate key performance metrics."""
        returns = self.portfolio_value.pct_change().dropna()
        sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252 if self.time_horizon == 'daily' else 52 if self.time_horizon == 'weekly' else 12)
        max_drawdown = (self.portfolio_value - self.portfolio_value.cummax()).min()
        return {
            'Sharpe Ratio': sharpe_ratio,
            'Max Drawdown': max_drawdown,
            'Final Portfolio Value': self.portfolio_value.iloc[-1]
        }

if __name__ == "__main__":
    # Example w more dummy data
    dates = pd.date_range(start='2025-01-01', end='2025-01-10', freq='D')
    stock_data = pd.DataFrame({
        'AAPL': [150, 152, 151, 155, 157, 160, 158, 162, 165, 164],  # Trending up
        'TSLA': [200, 198, 195, 190, 188, 185, 182, 180, 178, 175],  # Trending down
        'MSFT': [300, 302, 305, 303, 306, 308, 310, 312, 315, 314],  # Slight upward trend
        'GOOG': [120, 119, 118, 117, 116, 118, 120, 122, 121, 123]   # Mixed trend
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

    for horizon in ['daily', 'weekly', 'monthly']:
        backtest = Backtest(stock_data, sentiment_data, time_horizon=horizon)
        backtest.run()
        metrics = backtest.performance_metrics()
        print(f"{horizon} Metrics:", metrics)