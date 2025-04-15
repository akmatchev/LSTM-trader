import os
import logging
import datetime
import pandas as pd
import yfinance as yf
import praw

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")

# Directory definitions
RAW_DATA_DIR = "raw_data"
PROCESSED_DATA_DIR = "processed_data"
SENTIMENT_DATA_DIR = "sentiment_data"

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
    returns_data = {}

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

    return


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
  # 1. Fetch S&P 500 Data (25+ years)
  # -------------------------------
  sp500_data = get_existing_csv_paths(RAW_DATA_DIR)
  if not sp500_data:
    logging.info("Fetching historical data for the entire S&P 500...")
    sp500_data = fetch_sp500_data()
  else:
    logging.info("Using existing SP500 CSV files from raw_data.")
    

  # -------------------------------
  # 2. Process the Data
  # -------------------------------
  # Process both sample tickers and S&P 500 data if available
  if sp500_data:
    logging.info("Processing S&P 500 stock data...")
    process_stock_data(sp500_data)
  else:
    logging.warning("S&P 500 data is empty; skipping processing for S&P 500.")

  # -------------------------------
  # 3. Fetch Sentiment Data
  # -------------------------------
  # Example: Fetch posts from r/wallstreetbets; adjust query parameters as needed.
  subreddit_name = "wallstreetbets"
  search_query = "stocks"  # Could also be a specific ticker or sentiment term
  sentiment_posts = fetch_sentiment_data(subreddit_name, query=search_query, limit=50)

  # Complete main function
  logging.info("Data collection process is complete.")


if __name__ == "__main__":
  main()
