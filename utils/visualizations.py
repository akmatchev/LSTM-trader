import matplotlib.pyplot as plt
import seaborn as sns

def plot_correlation_heatmap(corr_matrix):
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
    plt.title('Stock Correlation Heatmap')
    plt.savefig('correlation_heatmap.png')

def plot_sentiment_trends(sentiment_scores, dates):
    plt.figure(figsize=(12, 6))
    plt.plot(dates, sentiment_scores, label='Sentiment Score')
    plt.title('Sentiment Trends Over Time')
    plt.legend()
    plt.savefig('sentiment_trends.png')

def plot_trading_signals(stock_data, signals):
    plt.figure(figsize=(12, 6))
    plt.plot(stock_data.index, stock_data, label='Price')
    for date, signal in signals.items():
        if signal == 'long':
            plt.axvline(date, color='g', linestyle='--')
        elif signal == 'short':
            plt.axvline(date, color='r', linestyle='--')
    plt.title('Trading Signals on Price Chart')
    plt.legend()
    plt.savefig('trading_signals.png')