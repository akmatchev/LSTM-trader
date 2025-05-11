import argparse
import pandas as pd
import yfinance as yf
import os
from datetime import datetime
from models.correlation_model import CorrelationModel
from models.sentiment_model import EnhancedSentimentModel
from models.trading_signal_model import TradingSignalModel
from matplotlib import pyplot as plt
from tests.backtest import Backtest
from utils.visualizations import plot_correlation_heatmap, plot_sentiment_trends, plot_trading_signals2, plot_pca_clusters

def load_stock_data(tickers, start_date, end_date, file_path=None):
    """Load stock data from CSV or Yahoo Finance."""
    if file_path and os.path.exists(file_path):
        data = pd.read_csv(file_path, index_col='Date', parse_dates=True)
        return data[tickers]
    else:
        data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=False)['Adj Close']
        if isinstance(data, pd.Series):
            data = data.to_frame()
        return data

def load_sentiment_data(file_path=None):
    """Load sentiment data from CSV or return dummy data if not provided."""
    if file_path and os.path.exists(file_path):
        return pd.read_csv(file_path)
    else:
        # Dummy sentiment data for testing
        dates = pd.date_range(start='2025-01-01', end='2025-01-10', freq='D')
        return pd.DataFrame({
            'text': [
                'AAPL beats earnings!', 'TSLA faces production delays',
                'MSFT announces new AI product', 'GOOG under regulatory scrutiny',
                'Market loves AAPL today', 'TSLA stock plummeting',
                'MSFT steady growth', 'GOOG mixed reviews on ad policy',
                'AAPL soaring high', 'TSLA CEO sparks controversy'
            ]
        })

def main(args):
    """Run the stock trading model pipeline."""
    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    tickers = [t.strip().upper() for t in args.tickers.split(',')]
    stock_data = load_stock_data(tickers, args.start_date, args.end_date, args.stock_file)
    sentiment_data = load_sentiment_data(args.sentiment_file)

    corr_model = CorrelationModel(n_clusters=3)
    sent_model = EnhancedSentimentModel()
    trade_model = TradingSignalModel(corr_model, sent_model, variant=args.variant)

    backtest = Backtest(stock_data, sentiment_data, time_horizon=args.horizon, initial_cash=10000)
    backtest.run()
    metrics = backtest.performance_metrics()

    metrics_file = os.path.join(output_dir, f'metrics_{args.horizon}_{timestamp}.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"{args.horizon} Metrics:\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")

    corr_matrix = corr_model.compute_correlations(stock_data)
    plot_correlation_heatmap(corr_matrix)
    plt.savefig(os.path.join(output_dir, f'correlation_heatmap_{timestamp}.png'))
    plt.close()

    if not sentiment_data.empty:
        sentiments, probs = sent_model.classify_sentiment(sentiment_data['text'].tolist())
        sentiment_scores = sent_model.score_sentiment(sentiments, probs)
        dates = stock_data.index[:len(sentiment_scores)]
        plot_sentiment_trends(sentiment_scores, dates)
        plt.savefig(os.path.join(output_dir, f'sentiment_trends_{timestamp}.png'))
        plt.close()

    signals = trade_model.generate_signals(stock_data[-1:], sentiment_data[-1:], args.horizon)
    plot_trading_signals2(stock_data[tickers[0]], signals)
    plt.savefig(os.path.join(output_dir, f'trading_signals_{tickers[0]}_{timestamp}.png'))
    plt.close()

    clusters = corr_model.cluster_stocks(corr_matrix)
    pca_coords = corr_model.reduce_dimensions(corr_matrix)
    plot_pca_clusters(pca_coords, clusters, labels=corr_matrix.columns)
    plt.savefig(os.path.join(output_dir, f'pca_clusters_{timestamp}.png'))
    plt.close()

    print(f"Backtest complete. Metrics saved to {metrics_file}")
    print(f"Plots saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Market Correlation and Sentiment-Based Stock Trading Model")
    parser.add_argument('--horizon', default='daily', choices=['intraday', 'daily', 'weekly', 'monthly'],
                        help="Time horizon for trading signals")
    parser.add_argument('--tickers', default='AAPL,TSLA,MSFT,GOOG',
                        help="Comma-separated list of stock tickers")
    parser.add_argument('--stock_file', default=None,
                        help="Path to CSV file with stock data")
    parser.add_argument('--sentiment_file', default=None,
                        help="Path to CSV file with sentiment data")
    parser.add_argument('--start_date', default='2023-01-01',
                        help="Start date for stock data (YYYY-MM-DD)")
    parser.add_argument('--end_date', default='2025-01-01',
                        help="End date for stock data (YYYY-MM-DD)")
    parser.add_argument('--variant', default='full', choices=['full','no_corr','no_sent','static','lag_sent'],
                        help="Ablation variant to run (see paper Table 2)")
    args = parser.parse_args()
    main(args)