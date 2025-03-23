from transformers import BertTokenizer, BertForSequenceClassification
import torch

class SentimentModel:
    def __init__(self, model_name='yiyanghkust/finbert-tone'):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def classify_sentiment(self, text_list):
        """Classify sentiment of text data with probabilities."""
        inputs = self.tokenizer(text_list, return_tensors='pt', padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        predictions = torch.argmax(logits, dim=1)
        return predictions.cpu().numpy(), probs.cpu().numpy()

    def score_sentiment(self, sentiments, probs, weight_factor=0.5):
        """Convert sentiment predictions to weighted scores."""
        # sentiments: 0 (negative), 1 (neutral), 2 (positive)
        # probs: softmax probabilities for each class
        scores = []
        for i, s in enumerate(sentiments):
            if s == 2:  # Positive
                score = 1 * (1 + weight_factor * probs[i][2])
            elif s == 0:  # negative
                score = -1 * (1 + weight_factor * probs[i][0])
            else:  # neutral
                score = 0
            scores.append(score)
        return scores