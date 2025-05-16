import torch
import torch.nn as nn
from transformers import (
    BertTokenizer, 
    BertForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    EarlyStoppingCallback,
    TrainerCallback, 
    TrainerState, 
    TrainerControl
)
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import logging
import os
import json
import time
from datetime import timedelta
import re
from typing import Dict, List, Tuple, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class DetailedCheckpointCallback(TrainerCallback):
    """Callback for saving checkpoints with additional metrics and timing information."""
    
    def __init__(self, save_interval=30, patience=3):
        self.save_interval = save_interval  # Minutes between checkpoints
        self.last_save_time = time.time()
        self.best_eval_loss = float('inf')
        self.patience_counter = 0
        self.patience = patience
        
    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        # Save checkpoint based on time
        if (time.time() - self.last_save_time) / 60 > self.save_interval:
            control.should_save = True
            self.last_save_time = time.time()
            
        return control
        
    def on_evaluate(self, args, state: TrainerState, control: TrainerControl, metrics=None, **kwargs):
        # Check for improvement
        if metrics and 'eval_loss' in metrics:
            if metrics['eval_loss'] < self.best_eval_loss:
                self.best_eval_loss = metrics['eval_loss']
                self.patience_counter = 0
                
                # Save best model with special tag
                output_dir = f"{args.output_dir}/best_model_{state.global_step}"
                kwargs['model'].save_pretrained(output_dir)
                
                # Check if tokenizer is available in kwargs
                if 'tokenizer' in kwargs and kwargs['tokenizer'] is not None:
                    kwargs['tokenizer'].save_pretrained(output_dir)
                
                # Save metrics json
                with open(f"{output_dir}/metrics.json", 'w') as f:
                    json.dump(metrics, f, indent=2)
                
                logging.info(f"New best model saved at step {state.global_step} with eval_loss: {metrics['eval_loss']:.4f}")
            else:
                self.patience_counter += 1
                
            # Log patience counter
            logging.info(f"Patience: {self.patience_counter}/{self.patience}")
            
        return control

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
                  learning_rate: float = 2e-5, warmup_steps: int = 100,
                  gradient_accumulation_steps: int = 1,
                  checkpoint_interval: int = 30,  # Minutes
                  fp16: bool = True,  # Mixed precision training
                  resume_from_checkpoint: Optional[str] = None):
        """
        Fine-tune the model on custom financial data with enhanced checkpointing.
        
        :param train_dataset: Training dataset
        :param val_dataset: Validation dataset
        :param output_dir: Directory to save the fine-tuned model
        :param epochs: Number of training epochs
        :param batch_size: Training batch size
        :param learning_rate: Learning rate
        :param warmup_steps: Number of warmup steps
        :param gradient_accumulation_steps: Number of steps to accumulate gradients
        :param checkpoint_interval: Save checkpoint every X minutes
        :param fp16: Whether to use mixed precision training
        :param resume_from_checkpoint: Path to checkpoint to resume from
        :return: Trainer instance for further analysis
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Training arguments with GPU optimization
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
            save_total_limit=5,  # Keep more checkpoints
            learning_rate=learning_rate,
            fp16=fp16,  # Mixed precision training for GPU
            gradient_accumulation_steps=gradient_accumulation_steps,  # Helps with memory issues
            report_to="tensorboard",  # For visualization in notebooks
            dataloader_num_workers=4,  # Parallel data loading
            disable_tqdm=False,  # Show progress bars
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
        
        # Initialize trainer with custom checkpoint callback
        checkpoint_callback = DetailedCheckpointCallback(save_interval=checkpoint_interval)
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=3),
                checkpoint_callback
            ],
            tokenizer=self.tokenizer  # Added for proper tokenizer saving
        )
        
        # Train the model
        logging.info("Starting fine-tuning...")
        
        # Resume from checkpoint if provided
        if resume_from_checkpoint:
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            trainer.train()
        
        # Save the final model
        trainer.save_model(os.path.join(output_dir, "final_model"))
        self.tokenizer.save_pretrained(os.path.join(output_dir, "final_model"))
        
        logging.info(f"Fine-tuning complete. Final model saved to {output_dir}/final_model")
        return trainer  # Return trainer for further analysis
    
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
    
    def auto_label_data(self, df: pd.DataFrame, text_column: str = 'body', 
                       confidence_threshold: float = 0.8) -> pd.DataFrame:
        """
        Automatically label data using the pre-trained model with confidence threshold.
        
        :param df: DataFrame containing Reddit posts
        :param text_column: Column name containing the text to analyze
        :param confidence_threshold: Minimum confidence threshold to assign a label
        :return: DataFrame with added sentiment labels
        """
        texts = df[text_column].fillna('').tolist()
        
        # Get predictions and probabilities
        predictions, probabilities = self.classify_sentiment(texts)
        
        # Get confidence scores (max probability)
        confidence = np.max(probabilities, axis=1)
        
        # Add predictions to dataframe
        df['predicted_sentiment'] = predictions
        df['sentiment_confidence'] = confidence
        
        # Only assign label if confidence exceeds threshold
        df['label'] = [pred if conf >= confidence_threshold else 1 for pred, conf in zip(predictions, confidence)]
        df['is_confident'] = confidence >= confidence_threshold
        
        return df
    
    def create_balanced_dataset(self, df: pd.DataFrame, n_samples: int = 50000,
                              min_confidence: float = 0.9) -> pd.DataFrame:
        """
        Create a balanced dataset for fine-tuning from auto-labeled data.
        
        :param df: DataFrame with auto-labeled sentiment
        :param n_samples: Total number of samples to include
        :param min_confidence: Minimum confidence to include a sample
        :return: Balanced DataFrame for training
        """
        # Filter by confidence
        confident_df = df[df['sentiment_confidence'] >= min_confidence].copy()
        
        # Get balanced samples from each class
        samples_per_class = n_samples // 3
        
        balanced_data = []
        for label in [0, 1, 2]:  # negative, neutral, positive
            class_df = confident_df[confident_df['predicted_sentiment'] == label]
            
            # If not enough samples, take what's available
            if len(class_df) <= samples_per_class:
                balanced_data.append(class_df)
            else:
                balanced_data.append(class_df.sample(samples_per_class, random_state=42))
        
        return pd.concat(balanced_data).reset_index(drop=True)
    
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


# Helper functions for data processing

def preprocess_reddit_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess Reddit data for sentiment analysis.
    
    :param df: Raw Reddit dataframe
    :return: Processed dataframe
    """
    # Basic cleaning
    df = df.copy()
    
    # Handle missing values
    if 'title' in df.columns:
        df['title'] = df['title'].fillna('')
    
    if 'selftext' in df.columns:
        df['selftext'] = df['selftext'].fillna('')
    
    # Combine title and selftext for submissions
    if 'selftext' in df.columns and 'title' in df.columns:
        df['full_text'] = df['title'] + " " + df['selftext']
    elif 'body' in df.columns:
        df['full_text'] = df['body']
    elif 'title' in df.columns:
        df['full_text'] = df['title']
    
    # Extract ticker mentions using regex (basic example)
    ticker_pattern = r'\$([A-Z]{1,5})\b'
    df['mentioned_tickers'] = df['full_text'].apply(
        lambda x: re.findall(ticker_pattern, str(x))
    )
    
    return df

def split_data_for_training(df: pd.DataFrame, train_ratio: float = 0.8, 
                          val_ratio: float = 0.1, test_ratio: float = 0.1, 
                          random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train, validation, and test sets.
    
    :param df: DataFrame to split
    :param train_ratio: Ratio for training set
    :param val_ratio: Ratio for validation set
    :param test_ratio: Ratio for test set
    :param random_state: Random seed
    :return: Tuple of (train_df, val_df, test_df)
    """
    assert train_ratio + val_ratio + test_ratio == 1.0, "Ratios must sum to 1"
    
    # Shuffle data
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    # Calculate split indices
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    # Split data
    train_df = df[:train_end].copy()
    val_df = df[train_end:val_end].copy()
    test_df = df[val_end:].copy()
    
    return train_df, val_df, test_df

def create_datasets_from_dataframes(
    train_df: pd.DataFrame, 
    val_df: pd.DataFrame, 
    test_df: pd.DataFrame, 
    tokenizer: BertTokenizer, 
    text_column: str = 'full_text',
    label_column: str = 'label'
) -> Tuple[FinanceTextDataset, FinanceTextDataset, FinanceTextDataset]:
    """
    Create datasets from DataFrames for fine-tuning.
    
    :param train_df: Training DataFrame
    :param val_df: Validation DataFrame
    :param test_df: Test DataFrame
    :param tokenizer: BERT tokenizer
    :param text_column: Name of text column
    :param label_column: Name of label column
    :return: Tuple of (train_dataset, val_dataset, test_dataset)
    """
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

def auto_label_in_chunks(model, data_dict, chunk_size=5000, confidence_threshold=0.8):
    """
    Auto-label datasets in chunks to avoid memory issues.
    
    :param model: EnhancedSentimentModel instance
    :param data_dict: Dictionary of DataFrames to label
    :param chunk_size: Size of chunks to process
    :param confidence_threshold: Confidence threshold for labeling
    :return: Dictionary of labeled DataFrames
    """
    labeled_data = {}
    
    for name, df in data_dict.items():
        logging.info(f"Auto-labeling {name}...")
        chunks = []
        
        # Process in chunks
        for i in range(0, len(df), chunk_size):
            end_idx = min(i + chunk_size, len(df))
            logging.info(f"  Processing chunk {i//chunk_size + 1}/{(len(df) + chunk_size - 1)//chunk_size}")
            
            chunk = df.iloc[i:end_idx].copy()
            labeled_chunk = model.auto_label_data(
                chunk, 
                text_column='full_text', 
                confidence_threshold=confidence_threshold
            )
            chunks.append(labeled_chunk)
        
        # Combine all chunks
        labeled_data[name] = pd.concat(chunks).reset_index(drop=True)
        
        # Print statistics
        confident_count = labeled_data[name]['is_confident'].sum()
        total_count = len(labeled_data[name])
        logging.info(f"  Confident samples: {confident_count} out of {total_count} ({confident_count/total_count*100:.2f}%)")
        logging.info(f"  Label distribution: {labeled_data[name]['label'].value_counts().to_dict()}")
        
    return labeled_data