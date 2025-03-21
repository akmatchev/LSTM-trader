from models.correlation_model import CorrelationModel
from models.sentiment_model import SentimentModel
from models.trading_signal_model import TradingSignalModel
import pandas as pd

if __name__ == "__main__":
    stock_data = pd.read_csv('data/stock_data.csv', index_col=0)
    sentiment_data = pd.read_csv('data/sentiment_data.csv')

    corr_model = CorrelationModel()
    sent_model = SentimentModel()
    trade_model = TradingSignalModel(corr_model, sent_model)

    trade_model.generate_signals(stock_data, sentiment_data)

    final_value = 0
    print(f"Portfolio Value: ${final_value}")