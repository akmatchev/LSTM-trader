import os
import logging
import datetime
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import yfinance as yf
import praw

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")

# Directory definitions
RAW_DATA_DIR = "raw_data"
PROCESSED_DATA_DIR = "processed_data"
SENTIMENT_DATA_DIR = "sentiment_data"
LSTM_DATA_DIR = "lstm_data"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SENTIMENT_DATA_DIR]:
    if not os.path.exists(directory):
        os.makedirs(directory)


def fetch_historical_stock_data(tickers, start_date, end_date, interval="1d"):
    """
    Fetch historical stock data for a list of tickers using yfinance.
    Data is saved as CSV files (one file per ticker) in the RAW_DATA_DIR directory.

    :param tickers: List of stock symbols.
    :param start_date: Start date string in 'YYYY-MM-DD' format.
    :param end_date: End date string in 'YYYY-MM-DD' format.
    :param interval: Data interval (default '1d').
    :return: Dictionary mapping ticker to its data DataFrame.
    """
    csv_paths = {}
    for ticker in tickers:
        logging.info(f"Fetching data for {ticker} from {start_date} to {end_date}...")
        try:
            df = yf.download(ticker, start=start_date, end=end_date, interval=interval, progress=False)
            if df.empty:
                logging.warning(f"No data found for ticker: {ticker}")
                continue
            # Save raw data to CSV
            file_path = os.path.join(RAW_DATA_DIR, f"{ticker}.csv")
            df.to_csv(file_path)
            logging.info(f"Saved data for {ticker} to {file_path}")
            csv_paths[ticker] = file_path
        except Exception as e:
            logging.error(f"Error fetching data for {ticker}: {e}")
    return csv_paths


def get_sp500_tickers():
    """
    Retrieve the list of S&P 500 companies by scraping the Wikipedia page.
    
    :return: List of ticker symbols.
    """
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = pd.read_html(url)
        df = tables[0]  # The first table contains the list
        tickers = df["Symbol"].tolist()
        # Clean ticker symbols if necessary (e.g., some tickers might have dots instead of hyphens)
        tickers = [ticker.replace('.', '-') for ticker in tickers]
        logging.info(f"Retrieved {len(tickers)} tickers from the S&P 500 list.")
        return tickers
    except Exception as e:
        logging.error("Error retrieving S&P 500 tickers: %s", e)
        return []


def fetch_sp500_data():
    """
    Fetch historical data for the entire S&P 500 companies over the past 25 years (from 2000 to today).
    
    :return: Dictionary mapping S&P 500 ticker to its data DataFrame.
    """
    # Get S&P 500 tickers
    sp500_tickers = get_sp500_tickers()
    if not sp500_tickers:
        logging.error("No S&P 500 tickers retrieved. Exiting fetch_sp500_data().")
        return {}

    # Define the date range for the past 25 years (from 2000-01-01 to today)
    start_date = "2000-01-01"
    end_date = datetime.date.today().strftime("%Y-%m-%d")
    logging.info(f"Fetching S&P 500 data from {start_date} to {end_date}.")

    csv_paths = fetch_historical_stock_data(sp500_tickers, start_date, end_date)
    return csv_paths

def get_existing_csv_paths(directory=RAW_DATA_DIR):
    """
    Scan the given directory for CSV files and build a dictionary that maps
    ticker symbols (extracted from the filename) to the CSV file's path.
    
    :param directory: Directory to search for CSV files.
    :return: Dictionary mapping ticker to CSV file path.
    """
    csv_paths = {}
    for file_name in os.listdir(directory):
        if file_name.endswith(".csv"):
            # Assumes file naming pattern is "<TICKER>.csv"
            ticker = file_name.rsplit(".", 1)[0]
            csv_paths[ticker] = os.path.join(directory, file_name)
    logging.info(f"Found {len(csv_paths)} CSV files in {directory}.")
    return csv_paths

def process_stock_data(csv_paths_dict):
    """
    Process raw stock data CSVs to compute additional metrics, such as daily returns and moving averages.
    Also generates a correlation matrix based on the daily returns of all stocks.
    
    This function reads each CSV (using the mapping provided by csv_paths_dict), calculates
    the necessary metrics, then saves the processed data to the PROCESSED_DATA_DIR.
    
    :param csv_paths_dict: Dictionary mapping ticker to the corresponding CSV file path.
    :return: Tuple consisting of:
             - A dictionary mapping ticker to its processed DataFrame.
             - A DataFrame containing the correlation matrix of daily returns.
    """
    processed_data = {}

    for ticker, file_path in csv_paths_dict.items():
        try:
            date_format = "%Y-%m-%d"
            # Load the raw CSV
            df = pd.read_csv(file_path, index_col=0, parse_dates=True, date_format=date_format)
            # Ensure the index is converted to datetime (if not already)
            df.index = pd.to_datetime(df.index, format=date_format, errors="coerce")
            # Determine which price column to use: prefer "Adj Close", fallback to "Close"
            price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
            # Convert the price column to numeric values (coerce errors to NaN)
            df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
            # Compute daily percentage change (daily returns)
            df["Daily_Return"] = df[price_col].pct_change()
            # Compute moving averages (50-day and 200-day)
            df["MA50"] = df[price_col].rolling(window=50).mean()
            df["MA200"] = df[price_col].rolling(window=200).mean()
            processed_data[ticker] = df
            returns_data[ticker] = df["Daily_Return"]
            # Save the processed data to CSV
            processed_file_path = os.path.join(PROCESSED_DATA_DIR, f"{ticker}_processed.csv")
            df.to_csv(processed_file_path)
            logging.info(f"Saved processed data for {ticker} to {processed_file_path}")
        except Exception as e:
            logging.error(f"Error processing data for ticker {ticker} from file {file_path}: {e}")

    return processed_data

def create_correlation_matrix_from_csv():
    """Create correlation matrix from existing processed CSV files."""
    returns_data = {}
    
    processed_files = [f for f in os.listdir(PROCESSED_DATA_DIR) if f.endswith("_processed.csv")]
    logging.info(f"Creating correlation matrix from {len(processed_files)} files...")
    
    for filename in processed_files:
        ticker = filename.replace("_processed.csv", "")
        file_path = os.path.join(PROCESSED_DATA_DIR, filename)
        
        try:
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            if "Daily_Return" in df.columns:
                returns = df["Daily_Return"].dropna()
                if len(returns) > 0:
                    returns_data[ticker] = returns
        except Exception as e:
            logging.error(f"Error loading {filename}: {e}")
    
    if not returns_data:
        logging.error("No valid returns data found")
        return None
    
    # Create correlation matrix
    returns_df = pd.DataFrame(returns_data)
    correlation_matrix = returns_df.corr()
    
    # Save correlation matrix
    corr_file_path = os.path.join(PROCESSED_DATA_DIR, "correlation_matrix.csv")
    correlation_matrix.to_csv(corr_file_path)
    logging.info(f"Saved correlation matrix ({correlation_matrix.shape}) to {corr_file_path}")
    
    return correlation_matrix

def load_processed_data_from_csv():
    """Load all processed stock data from CSV files."""
    processed_data = {}
    
    for filename in os.listdir(PROCESSED_DATA_DIR):
        if filename.endswith("_processed.csv"):
            ticker = filename.replace("_processed.csv", "")
            file_path = os.path.join(PROCESSED_DATA_DIR, filename)
            
            try:
                df = pd.read_csv(file_path, index_col=0, parse_dates=True)
                processed_data[ticker] = df
            except Exception as e:
                logging.error(f"Error loading {filename}: {e}")
    
    return processed_data

def calculate_rsi(prices, period=14):
    """Calculate Relative Strength Index (RSI)."""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def prepare_lstm_sequences(stock_data: pd.DataFrame, sequence_length: int = 10, 
                          price_col: str = "Adj Close") -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare time series sequences for LSTM training.
    
    :param stock_data: DataFrame with stock price history
    :param sequence_length: Number of past days to use for prediction
    :param price_col: Column name for stock prices
    :return: Tuple of (X, y) for LSTM training
    """
    if price_col not in stock_data.columns:
        price_col = "Close"
    
    # Extract prices and drop NaN values
    prices = stock_data[price_col].dropna().values
    
    # Create sequences
    X, y = [], []
    for i in range(sequence_length, len(prices)):
        X.append(prices[i-sequence_length:i])
        y.append(prices[i])
    
    return np.array(X), np.array(y)


def prepare_lstm_data_for_all_stocks(processed_data: Dict[str, pd.DataFrame], 
                                   sequence_length: int = 10) -> Dict[str, Dict]:
    """
    Prepare LSTM training data for all stocks.
    
    :param processed_data: Dictionary of processed stock DataFrames
    :param sequence_length: Number of past days to use for prediction
    :return: Dictionary containing LSTM-ready data for each stock
    """
    lstm_data = {}
    
    for ticker, df in processed_data.items():
        X, y = prepare_lstm_sequences(df, sequence_length)
        
        # Split data into train/test (80/20 split)
        train_size = int(len(X) * 0.8)
        
        lstm_data[ticker] = {
            'X_train': X[:train_size],
            'y_train': y[:train_size],
            'X_test': X[train_size:],
            'y_test': y[train_size:],
            'sequence_length': sequence_length,
            'raw_data': df
        }
        
        # Save LSTM data
        lstm_file_path = os.path.join(LSTM_DATA_DIR, f"{ticker}_lstm_data.npz")
        np.savez(lstm_file_path, 
                X_train=X[:train_size],
                y_train=y[:train_size],
                X_test=X[train_size:],
                y_test=y[train_size:])
        
        logging.info(f"Saved LSTM data for {ticker} to {lstm_file_path}")
    
    return lstm_data

def fetch_sentiment_data(subreddit_name, query="", limit=100):
    """
    Fetch sentiment-related posts and comments from a given subreddit using PRAW.
    This function retrieves posts matching an optional query term.

    :param subreddit_name: Name of the subreddit (e.g., 'wallstreetbets').
    :param query: Optional search query to filter posts (e.g., a specific stock ticker or sentiment term).
    :param limit: Maximum number of posts to retrieve.
    :return: List of dictionaries, each containing key information from a Reddit submission.
    """
    # Read credentials from environment variables (ensure these are set beforehand)
    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT", "StockSentimentAnalysis by /u/your_username")
    
    if not (client_id and client_secret):
        logging.error("Missing Reddit API credentials. Please set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET.")
        return []

    try:
        reddit = praw.Reddit(client_id=client_id,
                             client_secret=client_secret,
                             user_agent=user_agent)
        subreddit = reddit.subreddit(subreddit_name)
        # Use Reddit's search API to retrieve posts by query.
        posts = []
        logging.info(f"Fetching up to {limit} posts from r/{subreddit_name} with query: '{query}'")
        for submission in subreddit.search(query, limit=limit):
            post_data = {
                "title": submission.title,
                "selftext": submission.selftext,
                "score": submission.score,
                "created": datetime.datetime.fromtimestamp(submission.created_utc),
                "url": submission.url
            }
            posts.append(post_data)

        # Save the sentiment posts as CSV
        df_posts = pd.DataFrame(posts)
        file_path = os.path.join(SENTIMENT_DATA_DIR, f"{subreddit_name}_sentiment_posts.csv")
        df_posts.to_csv(file_path, index=False)
        logging.info(f"Saved sentiment data to {file_path}")
        return posts
    except Exception as e:
        logging.error("Error fetching sentiment data: %s", e)
        return []

def main():
    # -------------------------------
    # 1. Check for Existing Data
    # -------------------------------
    sp500_data = get_existing_csv_paths(RAW_DATA_DIR)
    if not sp500_data:
        logging.info("Fetching historical data for the entire S&P 500...")
        sp500_data = fetch_sp500_data()
    else:
        logging.info("Using existing S&P 500 CSV files from raw_data.")
    
    # -------------------------------
    # 2. Process Data if Needed
    # -------------------------------
    processed_files = get_existing_csv_paths(PROCESSED_DATA_DIR)
    
    # Only process if we're missing processed files
    process_needed = False
    for ticker in sp500_data.keys():
        if f"{ticker}_processed" not in processed_files:
            process_needed = True
            break
    
    # Set this flag only if you want to force reprocessing
    force_reprocess = False
    
    if (process_needed or force_reprocess) and sp500_data:
        logging.info("Processing S&P 500 stock data...")
        process_stock_data(sp500_data)
    else:
        logging.info("Using existing processed data.")
    
    # -------------------------------
    # 3. Create/Load Correlation Matrix
    # -------------------------------
    correlation_matrix_path = os.path.join(PROCESSED_DATA_DIR, "correlation_matrix.csv")
    
    if os.path.exists(correlation_matrix_path):
        try:
            correlation_matrix = pd.read_csv(correlation_matrix_path, index_col=0)
            # Check if matrix is valid (not empty)
            if correlation_matrix.shape[0] > 0:
                logging.info(f"Using existing correlation matrix ({correlation_matrix.shape}).")
            else:
                logging.info("Correlation matrix is empty, recreating...")
                correlation_matrix = create_correlation_matrix_from_csv()
        except Exception as e:
            logging.error(f"Error loading correlation matrix: {e}")
            correlation_matrix = create_correlation_matrix_from_csv()
    else:
        logging.info("Creating correlation matrix...")
        correlation_matrix = create_correlation_matrix_from_csv()
    
    # -------------------------------
    # 4. Load Processed Data for LSTM
    # -------------------------------
    processed_data = load_processed_data_from_csv()
    
    # -------------------------------
    # 5. Prepare LSTM Data if Needed
    # -------------------------------
    # Check if LSTM data already exists
    lstm_files_exist = False
    if os.path.exists(LSTM_DATA_DIR):
        lstm_files = [f for f in os.listdir(LSTM_DATA_DIR) if f.endswith("_lstm_data.npz")]
        lstm_files_exist = len(lstm_files) > 0
    
    if not lstm_files_exist:
        logging.info("Preparing LSTM training data...")
        lstm_data = prepare_lstm_data_for_all_stocks(processed_data)
        logging.info(f"Created LSTM data for {len(lstm_data)} stocks")
    else:
        logging.info("LSTM data already exists.")
    
    # -------------------------------
    # 6. Create Summary if Needed
    # -------------------------------
    summary_csv_path = os.path.join(LSTM_DATA_DIR, "lstm_data_summary.csv")
    
    if not os.path.exists(summary_csv_path):
        summary_data = []
        
        for ticker, df in processed_data.items():
            price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
            
            if price_col in df.columns:
                prices = df[price_col].dropna()
                
                if len(prices) > 10:
                    summary_data.append({
                        'ticker': ticker,
                        'start_date': prices.index[0],
                        'end_date': prices.index[-1],
                        'total_days': len(prices),
                        'mean_price': prices.mean(),
                        'std_price': prices.std(),
                        'mean_return': df['Daily_Return'].mean() if 'Daily_Return' in df.columns else None,
                        'std_return': df['Daily_Return'].std() if 'Daily_Return' in df.columns else None,
                        'lstm_file': f"{ticker}_lstm_data.npz"
                    })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(summary_csv_path, index=False)
        logging.info(f"Saved LSTM data summary to {summary_csv_path}")
    
    # -------------------------------
    # 7. Final Status Report
    # -------------------------------
    logging.info("\n--- Data Preparation Complete ---")
    logging.info(f"Raw data files: {len(sp500_data)}")
    logging.info(f"Processed data files: {len(processed_data)}")
    if correlation_matrix is not None:
        logging.info(f"Correlation matrix: {correlation_matrix.shape}")
    
    # List the files needed for LSTM training
    logging.info("\n--- Files for LSTM Training ---")
    logging.info(f"1. Correlation matrix: {correlation_matrix_path}")
    logging.info(f"2. LSTM data directory: {LSTM_DATA_DIR}/")
    logging.info(f"3. LSTM summary: {summary_csv_path}")
    
    all_files_ready = (
        os.path.exists(correlation_matrix_path) and
        os.path.exists(LSTM_DATA_DIR) and
        os.path.exists(summary_csv_path) and
        correlation_matrix is not None and
        correlation_matrix.shape[0] > 0
    )
    
    if all_files_ready:
        logging.info("\n✓ All LSTM training data is ready!")
    else:
        logging.warning("\n⚠ Some LSTM training data may be missing.")


if __name__ == "__main__":
    main()