import torch
import torch.nn as nn
from transformers import (
    BertTokenizer, 
    BertForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    EarlyStoppingCallback
)
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import logging
import os
import json
from typing import Dict, List, Tuple, Optional

class FinanceTextDataset(Dataset):
    """Custom dataset for fine-tuning FinBERT."""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class EnhancedSentimentModel:
    """Sentiment analysis model with fine-tuning capabilities."""
    
    def __init__(self, model_name: str = 'yiyanghkust/finbert-tone', device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained model and tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        
        # Label mapping
        self.label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        self.reverse_label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
        
        logging.info(f"Initialized sentiment model on {self.device}")
    
    def classify_sentiment(self, text_list: List[str], batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """
        Classify sentiment of text data with probabilities.
        
        :param text_list: List of texts to classify
        :param batch_size: Batch size for processing
        :return: Tuple of (predictions, probabilities)
        """
        self.model.eval()
        all_predictions = []
        all_probabilities = []
        
        with torch.no_grad():
            for i in range(0, len(text_list), batch_size):
                batch_texts = text_list[i:i + batch_size]
                
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=512
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                predictions = torch.argmax(logits, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probs.cpu().numpy())
        
        return np.array(all_predictions), np.array(all_probabilities)
    
    def score_sentiment(self, sentiments: np.ndarray, probs: np.ndarray, 
                       weight_factor: float = 0.5) -> List[float]:
        """
        Convert sentiment predictions to weighted scores.
        
        :param sentiments: Array of sentiment predictions (0=negative, 1=neutral, 2=positive)
        :param probs: Array of probability distributions
        :param weight_factor: Weight factor for confidence adjustment
        :return: List of sentiment scores
        """
        scores = []
        for i, sentiment in enumerate(sentiments):
            if sentiment == 2:  # Positive
                score = 1 * (1 + weight_factor * probs[i][2])
            elif sentiment == 0:  # Negative
                score = -1 * (1 + weight_factor * probs[i][0])
            else:  # Neutral
                score = 0
            scores.append(score)
        return scores
    
    def fine_tune(self, train_dataset: FinanceTextDataset, val_dataset: FinanceTextDataset,
                  output_dir: str, epochs: int = 3, batch_size: int = 16, 
                  learning_rate: float = 2e-5, warmup_steps: int = 100):
        """
        Fine-tune the model on custom financial data.
        
        :param train_dataset: Training dataset
        :param val_dataset: Validation dataset
        :param output_dir: Directory to save the fine-tuned model
        :param epochs: Number of training epochs
        :param batch_size: Training batch size
        :param learning_rate: Learning rate
        :param warmup_steps: Number of warmup steps
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=warmup_steps,
            weight_decay=0.01,
            logging_dir=os.path.join(output_dir, 'logs'),
            logging_steps=10,
            evaluation_strategy="steps",
            eval_steps=100,
            save_strategy="steps",
            save_steps=500,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_total_limit=2,
            learning_rate=learning_rate,
        )
        
        # Custom metrics computation
        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            predictions = np.argmax(predictions, axis=1)
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels, predictions, average='weighted'
            )
            acc = accuracy_score(labels, predictions)
            return {
                'accuracy': acc,
                'f1': f1,
                'precision': precision,
                'recall': recall
            }
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # Train the model
        logging.info("Starting fine-tuning...")
        trainer.train()
        
        # Save the fine-tuned model
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        logging.info(f"Fine-tuning complete. Model saved to {output_dir}")
    
    def load_fine_tuned_model(self, model_path: str):
        """
        Load a fine-tuned model from disk.
        
        :param model_path: Path to the fine-tuned model directory
        """
        self.model = BertForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.model.to(self.device)
        logging.info(f"Loaded fine-tuned model from {model_path}")
    
    def analyze_reddit_data(self, df: pd.DataFrame, text_column: str = 'full_text') -> pd.DataFrame:
        """
        Analyze sentiment of Reddit data using the model.
        
        :param df: DataFrame containing Reddit posts
        :param text_column: Column name containing the text to analyze
        :return: DataFrame with added sentiment columns
        """
        texts = df[text_column].fillna('').tolist()
        
        # Get predictions and probabilities
        predictions, probabilities = self.classify_sentiment(texts)
        
        # Add predictions to dataframe
        df['sentiment_label'] = predictions
        df['sentiment_name'] = [self.label_map[pred] for pred in predictions]
        df['sentiment_score'] = self.score_sentiment(predictions, probabilities)
        
        # Add individual probabilities
        df['prob_negative'] = probabilities[:, 0]
        df['prob_neutral'] = probabilities[:, 1]
        df['prob_positive'] = probabilities[:, 2]
        
        return df
    
    def aggregate_ticker_sentiment(self, df: pd.DataFrame, ticker: str) -> Dict:
        """
        Aggregate sentiment scores for a specific ticker.
        
        :param df: DataFrame with analyzed sentiment data
        :param ticker: Stock ticker symbol
        :return: Dictionary with aggregated sentiment metrics
        """
        if 'sentiment_score' not in df.columns:
            raise ValueError("DataFrame must have 'sentiment_score' column. Run analyze_reddit_data first.")
        
        # Filter for the specific ticker (case-insensitive)
        ticker_df = df[df['full_text'].str.contains(ticker, case=False, na=False)]
        
        if len(ticker_df) == 0:
            return {
                'ticker': ticker,
                'post_count': 0,
                'avg_sentiment': 0,
                'weighted_sentiment': 0,
                'positive_ratio': 0,
                'negative_ratio': 0,
                'neutral_ratio': 0
            }
        
        # Calculate sentiment metrics
        avg_sentiment = ticker_df['sentiment_score'].mean()
        
        # Weight by score and upvote ratio if available
        if 'score' in ticker_df.columns and 'upvote_ratio' in ticker_df.columns:
            weights = ticker_df['score'] * ticker_df['upvote_ratio']
            weighted_sentiment = np.average(ticker_df['sentiment_score'], weights=weights)
        else:
            weighted_sentiment = avg_sentiment
        
        # Calculate sentiment distribution
        sentiment_counts = ticker_df['sentiment_name'].value_counts()
        total_posts = len(ticker_df)
        
        return {
            'ticker': ticker,
            'post_count': total_posts,
            'avg_sentiment': avg_sentiment,
            'weighted_sentiment': weighted_sentiment,
            'positive_ratio': sentiment_counts.get('positive', 0) / total_posts,
            'negative_ratio': sentiment_counts.get('negative', 0) / total_posts,
            'neutral_ratio': sentiment_counts.get('neutral', 0) / total_posts
        }
    
    def batch_analyze_tickers(self, df: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
        """
        Analyze sentiment for multiple tickers.
        
        :param df: DataFrame with analyzed sentiment data
        :param tickers: List of stock ticker symbols
        :return: DataFrame with aggregated sentiment for each ticker
        """
        results = []
        for ticker in tickers:
            ticker_sentiment = self.aggregate_ticker_sentiment(df, ticker)
            results.append(ticker_sentiment)
        
        return pd.DataFrame(results)

# Helper function to create datasets from CSV files
def create_datasets_from_csv(train_csv: str, val_csv: str, test_csv: str, 
                           tokenizer: BertTokenizer, text_column: str = 'text',
                           label_column: str = 'label') -> Tuple[FinanceTextDataset, FinanceTextDataset, FinanceTextDataset]:
    """
    Create datasets from CSV files for fine-tuning.
    
    :param train_csv: Path to training CSV
    :param val_csv: Path to validation CSV
    :param test_csv: Path to test CSV
    :param tokenizer: BERT tokenizer
    :param text_column: Name of text column
    :param label_column: Name of label column
    :return: Tuple of (train_dataset, val_dataset, test_dataset)
    """
    # Load datasets
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)
    
    # Create datasets
    train_dataset = FinanceTextDataset(
        train_df[text_column].tolist(),
        train_df[label_column].tolist(),
        tokenizer
    )
    
    val_dataset = FinanceTextDataset(
        val_df[text_column].tolist(),
        val_df[label_column].tolist(),
        tokenizer
    )
    
    test_dataset = FinanceTextDataset(
        test_df[text_column].tolist(),
        test_df[label_column].tolist(),
        tokenizer
    )
    
    return train_dataset, val_dataset, test_dataset

# Example usage function
def main_finetune_example():
    """Example of how to use the enhanced sentiment model for fine-tuning."""
    
    # Initialize model
    sentiment_model = EnhancedSentimentModel()
    
    # Create datasets (assuming you have prepared CSV files)
    train_dataset, val_dataset, test_dataset = create_datasets_from_csv(
        'sentiment_finetune_data/train.csv',
        'sentiment_finetune_data/val.csv',
        'sentiment_finetune_data/test.csv',
        sentiment_model.tokenizer
    )
    
    # Fine-tune the model
    sentiment_model.fine_tune(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        output_dir='models/finbert_finetuned',
        epochs=3,
        batch_size=16
    )
    
    # Load the fine-tuned model
    sentiment_model.load_fine_tuned_model('models/finbert_finetuned')
    
    # Analyze new data
    reddit_df = pd.read_csv('sentiment_data/reddit_posts.csv')
    analyzed_df = sentiment_model.analyze_reddit_data(reddit_df)
    
    # Get ticker-specific sentiment
    tickers = ['AAPL', 'MSFT', 'GOOGL']
    ticker_sentiment = sentiment_model.batch_analyze_tickers(analyzed_df, tickers)
    
    return ticker_sentiment