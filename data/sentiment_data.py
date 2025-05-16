#!/usr/bin/env python3
import asyncio
import datetime
import os
import logging
import argparse
import asyncpraw
import pandas as pd
from typing import List, Dict, Any, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Define data directories
SENTIMENT_DATA_DIR = "sentiment_data"

# Create necessary directories
def ensure_directories():
    """Create necessary directories if they don't exist."""
    for directory in [SENTIMENT_DATA_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logging.info(f"Created directory: {directory}")

async def extract_post_data(submission) -> Dict[str, Any]:
    """
    Extract comprehensive data from a Reddit submission.
    
    Args:
        submission: AsyncPRAW submission object
    
    Returns:
        Dictionary containing post data
    """
    # Fetch author and other attributes that may require API calls
    author = await submission.author.load() if submission.author else None
    
    return {
        "id": submission.id,
        "title": submission.title,
        "selftext": submission.selftext,
        "score": submission.score,
        "upvote_ratio": submission.upvote_ratio,
        "num_comments": submission.num_comments,
        "created": datetime.datetime.fromtimestamp(submission.created_utc),
        "url": submission.url,
        "author": str(author) if author else "deleted",
        "subreddit": submission.subreddit.display_name,
        "full_text": submission.title + "\n" + submission.selftext
    }

async def fetch_sentiment_data(
    reddit: asyncpraw.Reddit,
    subreddit_name: str, 
    query: str = "", 
    limit: int = 100, 
    time_filter: str = "all"
) -> List[Dict[str, Any]]:
    """
    Fetch sentiment data from Reddit using asyncPRAW.
    
    Args:
        reddit: AsyncPRAW Reddit instance
        subreddit_name: Name of the subreddit (e.g., 'wallstreetbets')
        query: Optional search query to filter posts
        limit: Maximum number of posts to retrieve per query
        time_filter: Time filter ('day', 'week', 'month', 'year', 'all')
    
    Returns:
        List of dictionaries containing Reddit submissions
    """
    try:
        posts = []
        subreddit = await reddit.subreddit(subreddit_name)
        
        logging.info(f"Fetching up to {limit} posts from r/{subreddit_name} with query: '{query}'")
        
        # Fetch hot posts
        hot_count = limit // 3
        async for submission in subreddit.hot(limit=hot_count):
            post_data = await extract_post_data(submission)
            posts.append(post_data)
        
        # Fetch top posts
        top_count = limit // 3
        async for submission in subreddit.top(time_filter=time_filter, limit=top_count):
            post_data = await extract_post_data(submission)
            posts.append(post_data)
        
        # Search for query if provided
        if query:
            search_count = limit // 3
            async for submission in subreddit.search(query, limit=search_count):
                post_data = await extract_post_data(submission)
                posts.append(post_data)
        
        # Remove duplicates based on submission ID
        unique_posts = {post['id']: post for post in posts}.values()
        posts = list(unique_posts)
        
        # Save the sentiment posts as CSV
        df_posts = pd.DataFrame(posts)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(SENTIMENT_DATA_DIR, f"{subreddit_name}_{query}_{timestamp}.csv")
        df_posts.to_csv(file_path, index=False)
        logging.info(f"Saved {len(posts)} sentiment posts to {file_path}")
        
        return posts
    except Exception as e:
        logging.error(f"Error fetching sentiment data from r/{subreddit_name}: {e}")
        return []

async def fetch_stock_specific_sentiment(
    reddit: asyncpraw.Reddit,
    ticker: str, 
    subreddits: List[str] = ["wallstreetbets", "investing", "SecurityAnalysis", "stocks", "options"], 
    days_back: int = 30, 
    posts_per_subreddit: int = 100
) -> pd.DataFrame:
    """
    Fetch sentiment data specifically related to a stock ticker.
    
    Args:
        reddit: AsyncPRAW Reddit instance
        ticker: Stock ticker symbol
        subreddits: List of subreddits to search
        days_back: How many days back to search
        posts_per_subreddit: Number of posts to fetch per subreddit
    
    Returns:
        DataFrame containing all sentiment data for the ticker
    """
    all_posts = []
    
    for subreddit_name in subreddits:
        logging.info(f"Fetching {ticker} sentiment from r/{subreddit_name}")
        posts = await fetch_sentiment_data(
            reddit=reddit,
            subreddit_name=subreddit_name, 
            query=ticker, 
            limit=posts_per_subreddit, 
            time_filter="month"
        )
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

async def fetch_tickers_sentiment(
    reddit: asyncpraw.Reddit,
    tickers: List[str],
    subreddits: List[str] = ["wallstreetbets", "stocks", "investing", "SecurityAnalysis"],
    hours_lookback: int = 24,
    posts_per_ticker: int = 50
) -> Dict[str, pd.DataFrame]:
    """
    Fetch recent sentiment data for multiple stock tickers.
    
    Args:
        reddit: AsyncPRAW Reddit instance
        tickers: List of ticker symbols to analyze
        subreddits: List of subreddits to search
        hours_lookback: How many hours back to look for sentiment
        posts_per_ticker: Number of posts to fetch per ticker
    
    Returns:
        Dictionary mapping ticker to sentiment DataFrame
    """
    sentiment_results = {}
    
    for ticker in tickers:
        logging.info(f"Fetching sentiment for {ticker}")
        
        try:
            df = await fetch_stock_specific_sentiment(
                reddit=reddit,
                ticker=ticker,
                subreddits=subreddits,
                days_back=hours_lookback/24,  # Convert hours to days
                posts_per_subreddit=posts_per_ticker//len(subreddits)
            )
            
            if not df.empty:
                sentiment_results[ticker] = df
                logging.info(f"Found {len(df)} posts for {ticker}")
            else:
                logging.warning(f"No posts found for {ticker}")
        except Exception as e:
            logging.error(f"Error processing {ticker}: {e}")
    
    return sentiment_results

async def run_sentiment_collection(
    client_id: str,
    client_secret: str,
    user_agent: str,
    tickers: List[str],
    subreddits: Optional[List[str]] = None,
    hours_lookback: int = 24
):
    """
    Run the sentiment collection process end-to-end.
    
    Args:
        client_id: Reddit API client ID
        client_secret: Reddit API client secret
        user_agent: Reddit API user agent
        tickers: List of stock tickers to analyze
        subreddits: List of subreddits to search (optional)
        hours_lookback: How many hours back to look for posts
    """
    # Ensure directories exist
    ensure_directories()
    
    # Use default subreddits if none provided
    if subreddits is None:
        subreddits = ["wallstreetbets", "stocks", "investing", "SecurityAnalysis"]
    
    # Initialize Reddit API client
    reddit = asyncpraw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent
    )
    
    logging.info(f"Starting sentiment collection for tickers: {', '.join(tickers)}")
    
    # Fetch sentiment data for all tickers
    results = await fetch_tickers_sentiment(
        reddit=reddit, 
        tickers=tickers,
        subreddits=subreddits,
        hours_lookback=hours_lookback
    )
    
    # Generate summary
    summary = {ticker: len(df) for ticker, df in results.items()}
    logging.info(f"Sentiment collection complete. Summary: {summary}")
    
    # Close the Reddit session
    await reddit.close()
    
    return results

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Collect sentiment data from Reddit for stock tickers")
    
    # Required arguments
    parser.add_argument("--client-id", required=True, help="Reddit API client ID")
    parser.add_argument("--client-secret", required=True, help="Reddit API client secret")
    parser.add_argument("--user-agent", required=True, help="Reddit API user agent")
    
    # Optional arguments
    parser.add_argument("--tickers", required=True, nargs="+", help="Stock tickers to analyze")
    parser.add_argument("--subreddits", nargs="+", help="Subreddits to search")
    parser.add_argument("--hours", type=int, default=24, help="Hours of data to collect")
    
    return parser.parse_args()

async def main_async():
    """Async main function to run the script from command line."""
    args = parse_arguments()
    
    await run_sentiment_collection(
        client_id=args.client_id,
        client_secret=args.client_secret,
        user_agent=args.user_agent,
        tickers=args.tickers,
        subreddits=args.subreddits,
        hours_lookback=args.hours
    )

def main():
    """Entry point for the script."""
    asyncio.run(main_async())

if __name__ == "__main__":
    main()