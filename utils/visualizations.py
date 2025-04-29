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

def plot_trading_signals2(price_data, signals):
    """
    price_data : pd.Series or single-column pd.DataFrame of prices
    signals    : dict of {pd.Timestamp: 'long'|'short'|'hold'}
    """
    # if a DataFrame was passed, pull out its single column
    if isinstance(price_data, pd.DataFrame):
        if price_data.shape[1] == 1:
            series = price_data.iloc[:, 0]
        else:
            raise ValueError("plot_trading_signals expects a Series or a 1-column DataFrame")
    else:
        series = price_data

    plt.figure(figsize=(12, 6))
    plt.plot(series.index, series.values, label='Price')

    # Plot vertical lines only on dates that exist in the series
    for date, signal in signals.items():
        if date not in series.index:
            continue
        if signal == 'long':
            plt.axvline(date, color='g', linestyle='--', label='Long Signal')
        elif signal == 'short':
            plt.axvline(date, color='r', linestyle='--', label='Short Signal')

    # de-duplicate legend entries
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())

    plt.title('Trading Signals on Price Chart')
    plt.tight_layout()
    plt.savefig('trading_signals.png')
    plt.close()