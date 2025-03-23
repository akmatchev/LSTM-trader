import pandas as pd
import numpy as np
from models.trading_signal_model import TradingSignalModel
from models.correlation_model import CorrelationModel
from models.sentiment_model import SentimentModel

class Backtest:
    def __init__(self, stock_data, sentiment_data, initial_cash=10000):
        self.stock_data = stock_data
        self.sentiment_data = sentiment_data
        self.cash = initial_cash
        self.positions = {stock: 0 for stock in stock_data.columns}
        self.portfolio_value = initial_cash
        self.trades = []

    def run(self):
        """Run backtest over the data."""
        corr_model = CorrelationModel()
        sent_model = SentimentModel()
        trade_model = TradingSignalModel(corr_model, sent_model)

        for date in self.stock_data.index:
            daily_data = self.stock_data.loc[[date]]
            daily_sentiment = self.sentiment_data.iloc[:len(daily_data)]
            signals = trade_model.generate_signals(daily_data, daily_sentiment)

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

            self.portfolio_value = self.cash + sum(
                self.positions[stock] * daily_data[stock].iloc[0] for stock in self.positions
            )

    def performance_metrics(self):
        """Calculate key performance metrics."""
        returns = pd.Series([t[4] for t in self.trades]).pct_change().dropna()
        sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252)
        max_drawdown = (self.portfolio_value - self.portfolio_value.cummax()).min()
        return {
            'Sharpe Ratio': sharpe_ratio,
            'Max Drawdown': max_drawdown,
            'Final Portfolio Value': self.portfolio_value
        }

if __name__ == "__main__":
    # Example w dummy data
    stock_data = pd.DataFrame({'A': [100, 101, 102], 'B': [50, 49, 48]}, index=['2025-01-01', '2025-01-02', '2025-01-03'])
    sentiment_data = pd.DataFrame({'text': ['Good news', 'Bad news']})
    backtest = Backtest(stock_data, sentiment_data)
    backtest.run()
    metrics = backtest.performance_metrics()
    print(metrics)