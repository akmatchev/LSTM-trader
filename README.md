# **LSTM-Powered Market Prediction with Real-Time Retail Sentiment Analysis**

## **Running this**

First to start the backend run `python3 main.py`. Then you need to access the html file through the flask app on port 5001 so you can enter `http://127.0.0.1:5001/frontend.html` into your preferred web browser.

**Team Members:** Anton Matchev (akm99), Cole Gilbert (nsg68), Mateo Weiner (maw346)

AI Keywords: Machine Learning, Deep Learning, Natural Language Processing, Sentiment Analysis, Financial Market Prediction, Time Series Analysis

Application Setting: Our project is aimed at financial market analysis, specifically developing a model that identifies stock correlations based on historical market data and utilizes sentiment analysis from financial news and social media to determine long/short positions.

## **Techincal Set Up**

After creating a virtual environment and activating it, run `$ pip install -r requirements.txt`. The entry point is `main.py` so simply to run the program use `$ python3 main.py`. There are two testing approaches to ensure stability. The first is unit tests using pytest, which can be run with `$ pytest`. The config file for that is `pytest.ini`. The other testing strategy is a backtesting approach which can be run using `$ python3 tests/backtest.py`. We have 3 models to represent our entities and folders storing preprocessed and processed data.

## **Section 1**

The goal of our project is to develop an AI-driven stock trading model that integrates two major components: stock correlation analysis and sentiment-driven market positioning. By analyzing historical market data, we will establish relationships between different stocks to determine which ones tend to move together. Additionally, we will implement sentiment analysis to assess the impact of financial news and social media discussions on these stocks. Our model will then generate trading signals, suggesting long positions for positively correlated stocks and short positions for negatively correlated stocks based on sentiment trends.

This project aims to bridge quantitative market analysis with natural language processing techniques, creating a holistic trading strategy that reacts to both historical price movements and current market sentiment. If successful, our system will provide valuable insights into market behavior and serve as a robust framework for developing algorithmic trading strategies. The indicators generated from our model will lay the groundwork for creating diverse, adaptable trading approaches that take into aggregate both historical price data and current market sentiment.

## **Section 2**

We have three core AI components that are the aspects of our project. The first is the analysis of stock performance. We will initially collect historical stock price data and apply statistical methods such as the Pearson correlation coefficient and Granger causality tests to identify relationships between stocks, in a manner that resembles modern algorithmic pairs-trading strategies. This approach will enable us to identify pairs/groups of stocks that exhibit strong historical correlations, allowing us to potentially exploit temporary divergences in their price movements and identify them as potential trading signals. To do this, we will use various machine learning techniques such as clustering algorithms like K-Means and DBSCAN. Additionally, we will use dimensionality reduction techniques like Principal Component Analysis (PCA) to better understand the underlying relationships and remove irrelevant features. To empower our model with predictive capabilities, we will integrate time series forecasting techniques by implementing LSTM networks and ARIMA models to learn from our historical price data. These models will capture both long-term and short-term trends, enabling us to generate accurate forecasts of future stock price movements based on the correlations we have identified. It was also allow us to generate predictions/signals based on variable time periods, such as monthly, yearly, or intraday trading signals.

The second attribute of our project will be the sentiment analysis for determining market trends. To incorporate sentiment-driven insights, we will gather financial news articles, earnings reports, and social media discussions on platforms like Twitter, Instagram, or Reddit that relate to specific stocks. Sentiment classification will be performed using advanced natural language processing (NLP) models, such as BERT, FinBERT, and LSTM-based sentiment classifiers, to assess whether market sentiment is positive, negative, or neutral. A weighted scoring system will be developed to integrate sentiment scores with stock correlation insights, ensuring that trade decisions are influenced not only by historical price movements but also by market sentiment trends.

Lastly, we will incorporate trading signal generation based on the insights derived from correlation and sentiment analysis. If sentiment trends for a stock are positive and its correlated stocks have demonstrated a strong historical movement pattern, a long position will be suggested. Conversely, if sentiment analysis indicates negative trends and a stock exhibits an inverse correlation with another, a short position will be recommended. To further refine our strategy, we will incorporate reinforcement learning techniques to continuously optimize trading strategies through simulated backtesting results, ensuring adaptability and improved decision-making over time. In addition, our model will generate signals across multiple time horizons—ranging from intraday updates to weekly, monthly, and possibly yearly signals—enabling us to tailor recommendations based on both short-term market fluctuations and long-term trends. This multi-scale approach will allow the trading strategy to be dynamically adjusted to meet diverse investor objectives and market conditions.

## **Section 3**

To evaluate our system, we will use the following two approaches:

Backtesting Performance and Market Benchmarking: We will apply our trading strategy to historical stock data and compare its performance against traditional market indices such as the S\&P 500 and Nasdaq-100, as well as baseline strategies like buy-and-hold. This evaluation will determine whether our approach effectively generates excess returns over these benchmarks. Additionally, we will assess the accuracy of our stock correlation predictions by comparing them against observed price movements over time. Key metrics for this analysis will include RMSE (Root Mean Square Error) for correlation predictions, Sharpe ratio, Sortino ratio, maximum drawdown, and overall return percentage.

Sentiment Analysis Accuracy: To evaluate the reliability of our sentiment analysis, we will validate sentiment classifications against manually labeled datasets and expert financial assessments. This step ensures that our model accurately captures and interprets sentiment trends in financial news and social media discussions. The primary performance metric for sentiment classification will be the F1-score, which balances precision and recall to measure model effectiveness. By fine-tuning our NLP models and adjusting sentiment weightings in the trading strategy, we aim to improve predictive accuracy and minimize false signals.

Together these will form an overall strategy and model evaluation to determine the overall effectiveness of our approach.

## **Section 4**

Week 1-2: Data collection and preprocessing (historical stock data, sentiment datasets, construct dataloaders for NLP models, LSTMs).

Week 3-6: Implement stock correlation model (statistical analysis, clustering, forecasting). Develop sentiment analysis pipeline (NLP model selection, text processing, sentiment scoring) The core elements of our project can be completed concurrently and thus we will divide work up amongst ourselves and reevaluate as necessary.

Week 7: Integrate correlation analysis and sentiment-driven decision-making.

Week 8-9: Implement backtesting framework and evaluate trading performance.

Week 10: Fine-tune models and compare performance of different model configurations. Compare long-term and short-term performance.

Week 11: Conduct final experiments, document results, and begin report writing.

Week 12: Complete final report and prepare presentation.

Elements of this timeline may be adjusted to accommodate unforeseen obstacles or to adjust our project scope and goals. Our project is very ambitious and thus variations in this exact timeline are expected to effectively meet our objectives by the end of the semester.

## **Section 5**

### **Software Resources:**

- Yahoo Finance API (stock price data)

- Alpha Vantage API (market indicators)

- Twitter API / Reddit API (financial sentiment analysis)

- NLP Libraries: Hugging Face Transformers (BERT, FinBERT), NLTK, SpaCy

- Machine Learning Frameworks: TensorFlow, PyTorch, Scikit-learn

- Backtesting Library: Backtrader

### **Data Resources**

- Historical stock prices from Yahoo Finance

- Financial news articles from Bloomberg, Reuters, and MarketWatch

- Twitter and Reddit sentiment data from social media finance communities

- SEC filings and earnings reports from EDGAR database

## **Section 6**

This project is standalone and does not directly overlap with other coursework or research projects. However, some team members have prior experience with financial modeling, NLP, and sentiment analysis, which will help streamline implementation. The main motivation of this project is to gain hands-on-experience in two subject areas the group is very interested in: markets and ML/AI. We hope to include this project on our resumes as the we gear towards full-time job recruitments in software engineering, data science, and quantitative finance roles.

**References**

1. J. Bollen, H. Mao, and X. Zeng, "Twitter mood predicts the stock market," _Journal of Computational Science_, vol. 2, no. 1, pp. 1-8, 2011.

2. M. Baker and J. Wurgler, "Investor sentiment in the stock market," _Journal of Economic Perspectives_, vol. 21, no. 2, pp. 129-151, 2007.

3. T. Prakash, "Stock Price Prediction using Deep-Learning model," _IEEE Access_, 2024.

4. Alpha Vantage API Documentation:[ https://www.alphavantage.co/documentation/](https://www.alphavantage.co/documentation/)

5. Hugging Face NLP Models:[ https://huggingface.co/models](https://huggingface.co/models)

6. Reddit Sentiment Data: [https://www.kaggle.com/datasets/justinmiller/reddit-pennystock-data/data](https://www.kaggle.com/datasets/justinmiller/reddit-pennystock-data/data)
