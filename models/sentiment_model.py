from transformers import BertTokenizer, BertForSequenceClassification
import torch

class SentimentModel:
    def __init__(self, model_name='yiyanghkust/finbert-tone'):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def classify_sentiment(self, text_list):
        """Classify sentiment of text data."""
        inputs = self.tokenizer(text_list, return_tensors='pt', padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=1)
        return predictions.cpu().numpy()  # 0: negative, 1: neutral, 2: positive

    def score_sentiment(self, sentiments):
        """Convert sentiment predictions to scores."""
        return [1 if s == 2 else -1 if s == 0 else 0 for s in sentiments]