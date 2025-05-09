import datetime
import json
import praw
import os
import logging
import pandas as pd

FINETUNE_DATA_DIR = "sentiment_finetune_data"
SENTIMENT_DATA_DIR = "sentiment_data"

# Update the directory creation section to include the new directory
for directory in [FINETUNE_DATA_DIR]:
    if not os.path.exists(directory):
        os.makedirs(directory)

# Enhanced fetch_sentiment_data function (replace the existing one)
def fetch_sentiment_data(subreddit_name, query="", limit=100, time_filter="all"):
    """
    Enhanced sentiment data fetching with more comprehensive data collection.
    
    :param subreddit_name: Name of the subreddit (e.g., 'wallstreetbets').
    :param query: Optional search query to filter posts.
    :param limit: Maximum number of posts to retrieve per query.
    :param time_filter: Time filter ('day', 'week', 'month', 'year', 'all').
    :return: List of dictionaries containing Reddit submissions with comprehensive data.
    """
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
        
        posts = []
        logging.info(f"Fetching up to {limit} posts from r/{subreddit_name} with query: '{query}'")
        
        # Fetch hot, top, and searched posts for more comprehensive data
        for submission in subreddit.hot(limit=limit//3):
            post_data = extract_post_data(submission)
            posts.append(post_data)
        
        for submission in subreddit.top(time_filter=time_filter, limit=limit//3):
            post_data = extract_post_data(submission)
            posts.append(post_data)
        
        if query:
            for submission in subreddit.search(query, limit=limit//3):
                post_data = extract_post_data(submission)
                posts.append(post_data)
        
        # Remove duplicates based on submission ID
        unique_posts = {post['id']: post for post in posts}.values()
        posts = list(unique_posts)
        
        # Save the sentiment posts as CSV
        df_posts = pd.DataFrame(posts)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(SENTIMENT_DATA_DIR, f"{subreddit_name}_sentiment_posts_{timestamp}.csv")
        df_posts.to_csv(file_path, index=False)
        logging.info(f"Saved {len(posts)} sentiment posts to {file_path}")
        
        return posts
    except Exception as e:
        logging.error("Error fetching sentiment data: %s", e)
        return []

def extract_post_data(submission):
    """Extract comprehensive data from a Reddit submission."""
    return {
        "id": submission.id,
        "title": submission.title,
        "selftext": submission.selftext,
        "score": submission.score,
        "upvote_ratio": submission.upvote_ratio,
        "num_comments": submission.num_comments,
        "created": datetime.datetime.fromtimestamp(submission.created_utc),
        "url": submission.url,
        "author": str(submission.author) if submission.author else "deleted",
        "subreddit": submission.subreddit.display_name,
        "full_text": submission.title + "\n" + submission.selftext
    }

def fetch_stock_specific_sentiment(ticker, subreddits=["wallstreetbets", "investing", "SecurityAnalysis"], 
                                 days_back=30, posts_per_subreddit=100):
    """
    Fetch sentiment data specifically related to a stock ticker.
    
    :param ticker: Stock ticker symbol
    :param subreddits: List of subreddits to search
    :param days_back: How many days back to search
    :param posts_per_subreddit: Number of posts to fetch per subreddit
    :return: Combined DataFrame of all sentiment data for the ticker
    """
    all_posts = []
    
    for subreddit_name in subreddits:
        logging.info(f"Fetching {ticker} sentiment from r/{subreddit_name}")
        posts = fetch_sentiment_data(subreddit_name, query=ticker, 
                                   limit=posts_per_subreddit, time_filter="month")
        all_posts.extend(posts)
    
    if all_posts:
        df = pd.DataFrame(all_posts)
        
        # Filter for recent posts
        cutoff_date = datetime.datetime.now() - datetime.timedelta(days=days_back)
        df = df[pd.to_datetime(df['created']) >= cutoff_date]
        
        # Save ticker-specific data
        file_path = os.path.join(SENTIMENT_DATA_DIR, f"{ticker}_sentiment_data.csv")
        df.to_csv(file_path, index=False)
        logging.info(f"Saved {len(df)} posts for {ticker} to {file_path}")
        
        return df
    else:
        return pd.DataFrame()

def create_finetune_dataset(sentiment_csv_path, output_path=None):
    """
    Create a dataset suitable for fine-tuning FinBERT from labeled sentiment data.
    
    :param sentiment_csv_path: Path to CSV with labeled sentiment data
    :param output_path: Path to save the formatted dataset
    :return: Path to the saved dataset
    """
    df = pd.read_csv(sentiment_csv_path)
    
    # Expect columns: 'text', 'label' (where labels are 0=negative, 1=neutral, 2=positive)
    finetune_data = []
    for _, row in df.iterrows():
        if 'text' in row and 'label' in row:
            finetune_data.append({
                'text': row['text'],
                'label': row['label']
            })
    
    if output_path is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(FINETUNE_DATA_DIR, f"finetune_dataset_{timestamp}.json")
    
    with open(output_path, 'w') as f:
        json.dump(finetune_data, f, indent=2)
    
    logging.info(f"Created fine-tuning dataset with {len(finetune_data)} examples at {output_path}")
    return output_path

def prepare_reddit_data_for_finetune(reddit_csv_path, manual_labels_csv=None):
    """
    Prepare Reddit data for fine-tuning by adding manual labels.
    
    :param reddit_csv_path: Path to Reddit data CSV
    :param manual_labels_csv: Optional path to CSV with manual labels
    :return: DataFrame ready for fine-tuning
    """
    df = pd.read_csv(reddit_csv_path)
    
    # If manual labels are provided, merge them
    if manual_labels_csv and os.path.exists(manual_labels_csv):
        labels_df = pd.read_csv(manual_labels_csv)
        df = pd.merge(df, labels_df[['id', 'label']], on='id', how='left')
    
    # Create the text column (combine title and selftext)
    df['text'] = df['title'].fillna('') + ' ' + df['selftext'].fillna('')
    df['text'] = df['text'].str.strip()
    
    # Filter out empty texts and unlabeled data for training
    finetune_df = df[(df['text'].str.len() > 0) & (df['label'].notna())]
    
    # Save the prepared dataset
    output_path = os.path.join(FINETUNE_DATA_DIR, "reddit_finetune_ready.csv")
    finetune_df.to_csv(output_path, index=False)
    
    logging.info(f"Prepared {len(finetune_df)} labeled examples for fine-tuning")
    return finetune_df

def save_finetune_dataset_splits(df, test_size=0.2, val_size=0.1):
    """
    Split the fine-tuning dataset into train/val/test and save them.
    
    :param df: DataFrame with 'text' and 'label' columns
    :param test_size: Proportion of data for testing
    :param val_size: Proportion of data for validation
    :return: Paths to saved datasets
    """
    from sklearn.model_selection import train_test_split
    
    # First split: separate test set
    train_val, test = train_test_split(df, test_size=test_size, stratify=df['label'], random_state=42)
    
    # Second split: separate train and validation
    val_size_adjusted = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=val_size_adjusted, stratify=train_val['label'], random_state=42)
    
    # Save splits
    paths = {}
    for name, data in [('train', train), ('val', val), ('test', test)]:
        path = os.path.join(FINETUNE_DATA_DIR, f"{name}.csv")
        data.to_csv(path, index=False)
        paths[name] = path
        logging.info(f"Saved {name} dataset: {len(data)} examples to {path}")
    
    return paths

def fetch_current_sentiment_for_trading(sp500_tickers, hours_lookback=24):
    """
    Fetch recent sentiment data for all S&P 500 stocks for real-time trading.
    
    :param sp500_tickers: List of S&P 500 ticker symbols
    :param hours_lookback: How many hours back to look for sentiment
    :return: Dictionary mapping ticker to recent sentiment data
    """
    sentiment_results = {}
    cutoff_time = datetime.datetime.now() - datetime.timedelta(hours=hours_lookback)
    
    subreddits = ["wallstreetbets", "stocks", "investing", "SecurityAnalysis"]
    
    for ticker in sp500_tickers[:10]:  # Limit to avoid rate limits - adjust as needed
        logging.info(f"Fetching real-time sentiment for {ticker}")
        
        all_posts = []
        for subreddit in subreddits:
            try:
                posts = fetch_sentiment_data(subreddit, query=ticker, limit=50, time_filter="day")
                all_posts.extend(posts)
            except Exception as e:
                logging.error(f"Error fetching from r/{subreddit} for {ticker}: {e}")
                continue
        
        if all_posts:
            df = pd.DataFrame(all_posts)
            
            # Filter for recent posts
            df['created'] = pd.to_datetime(df['created'])
            df = df[df['created'] >= cutoff_time]
            
            # Save recent sentiment
            if len(df) > 0:
                file_path = os.path.join(SENTIMENT_DATA_DIR, f"{ticker}_current_sentiment.csv")
                df.to_csv(file_path, index=False)
                sentiment_results[ticker] = df
    
    return sentiment_results