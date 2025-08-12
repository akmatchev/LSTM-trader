from models.trainers import *
from utils.clustering import *
import pandas as pd
import os

# all the functions that will be visible to the frontend

name_to_model = {
    "lstm": SimpleLSTMForecasterTrainer,
    "seq2seq": Seq2SeqLSTMForecasterTrainer,
    "attention": AttentionLSTMForecasterTrainer,
    "stacked": StackedLSTMForecasterTrainer,
    "bidirectional": BidirectionalLSTMForecasterTrainer,
}


# get the path for the image of the graph given model and stock
def get_graph(model_str: str, stock_name: str) -> tuple[str | None, float | None, float | None]:
    ModelTrainerClass = name_to_model.get(model_str)
    if ModelTrainerClass is None:
        print(f"Error: Model type '{model_str}' not recognized.")
        return None, None, None

    # Instantiate the trainer with hyperparameters that match the 64‑hidden checkpoint files
    # and attempt to load the corresponding checkpoint automatically.
    model_params = {
        # simple LSTM forecaster
        "lstm": {
            "seq_len": 9,
            "hidden_size": 64,
            "lr": 1e-3,
            "batch_size": 32,
        },
        # stacked LSTM
        "stacked": {
            "seq_len": 9,
            "hidden_size": 64,
            "num_layers": 3,
            "dropout": 0.2,
            "lr": 1e-3,
            "batch_size": 32,
        },
        # bidirectional LSTM
        "bidirectional": {
            "seq_len": 9,
            "hidden_size": 64,
            "num_layers": 3,
            "dropout": 0.2,
            "lr": 1e-3,
            "batch_size": 32,
        },
        # seq2seq LSTM
        "seq2seq": {
            "seq_len": 9,
            "tgt_len": 3,
            "hidden_size": 64,
            "enc_layers": 1,
            "dec_layers": 1,
            "dropout": 0.2,
            "lr": 1e-3,
            "batch_size": 32,
        },
        # attention LSTM
        "attention": {
            "seq_len": 9,
            "hidden_size": 64,
            "num_layers": 3,
            "dropout": 0.2,
            "lr": 1e-3,
            "batch_size": 32,
        },
    }

    trainer_kwargs = model_params.get(model_str, {})
    trainer = ModelTrainerClass(**trainer_kwargs)

    # Try to load the matching checkpoint (if it exists)
    if hasattr(trainer, "load_checkpoint"):
        try:
            trainer.load_checkpoint()
        except Exception as e:
            # Non‑fatal: proceed without a checkpoint if none exists
            print(f"Warning: could not load checkpoint for '{model_str}': {e}")

    # 2. Get all available tickers
    ticker_filepath = f"data/processed_data/{stock_name}_processed.csv"

    try:
        df = pd.read_csv(ticker_filepath, index_col=0, parse_dates=True)

        if 'Close' not in df.columns:
            print(f"Error: 'Close' column not found for stock {stock_name}")
            return None, None, None
        series = df['Close'].dropna()
        if series.empty:
            print(f"Error: No 'Close' price data for stock {stock_name} after dropna.")
            return None, None, None

        series = series[int(len(series) * 0.8):]

        # Ensure test set is not empty
        if series.empty:
            print(f"Error: Test set is empty for stock {stock_name}.")
            return None, None, None

    except FileNotFoundError:
        print(f"Error: Data file for stock {stock_name} not found.")
        return None, None, None
    except Exception as e:
        print(f"Error loading data for {stock_name}: {e}")
        return None, None, None

    preds_for_profit: pd.Series
    if model_str == "seq2seq":
        # Seq2Seq evaluate returns (preds_df, actuals_df)
        preds_df, _ = trainer.evaluate(series)
        if 't+1' not in preds_df.columns:
            print(f"Error: 't+1' prediction column not found in Seq2Seq output for {stock_name}.")
            return None, None, None
        preds_for_profit = preds_df['t+1']
    else:
        # Other models evaluate returns (preds_series, actuals_series)
        preds_series, actuals_series = trainer.evaluate(series)
        preds_for_profit = preds_series
        # Ensure index alignment for profit calculation
        actuals_series = actuals_series.reindex(preds_for_profit.index)


    profit_series = trainer.compute_profit(series, preds_for_profit)

    # Calculate percentage gains
    # Use the price series aligned with the profit series index
    aligned_price_series = series.reindex(profit_series.index)
    
    if aligned_price_series.empty:
        print(f"Error: Aligned price series is empty for stock {stock_name}.")
        return None, None, None

    initial_price = aligned_price_series.iloc[0]
    final_price = aligned_price_series.iloc[-1]
    
    if initial_price == 0:
         print(f"Error: Initial price is zero for stock {stock_name}.")
         return None, None, None

    # Trading strategy gain: sum of daily profits
    trading_gain_dollars = profit_series.sum()
    trading_gain_percent = (trading_gain_dollars / initial_price) * 100

    # Buy and hold gain: change in price over the same period
    buy_and_hold_gain_dollars = final_price - initial_price
    buy_and_hold_gain_percent = (buy_and_hold_gain_dollars / initial_price) * 100


    filename_prefix = f"{model_str}_{stock_name}"
    
    # Call the modified plot function which now saves the file and returns its path
    # Signature is: plot_price_vs_cum_profit(self, price_series: pd.Series, profit_series: pd.Series, filename_prefix: str) -> str
    plot_path = trainer.plot_price_vs_cum_profit(price_series=series, 
                                                 profit_series=profit_series, 
                                                 filename_prefix=filename_prefix)
    
    print(f"Plot for {stock_name} with {model_str} model saved to: {plot_path}")
    return plot_path, trading_gain_percent, buy_and_hold_gain_percent


def similar_stocks(stock_name):
    # get all the stocks within the cluster from cluster_labels_k11.csv
    # then return the stock names
    cluster_labels = pd.read_csv('output/cluster_labels_k11.csv')
    # make a list of lists of tickers by cluster
    cluster_to_tickers = cluster_labels.groupby('cluster')['ticker'].apply(list).to_dict()
    tickers_by_cluster = list(cluster_to_tickers.values())
    for cluster in tickers_by_cluster:
        if stock_name in cluster:
            # remove the stock name from the list
            cluster.remove(stock_name)
            # randomize the list before returning
            return cluster
    return []

if __name__ == '__main__':
    from flask import Flask, request, jsonify, send_from_directory

    app = Flask(__name__)

    @app.route('/get_graph')
    def get_graph_route():
        model = request.args.get('model')
        stock = request.args.get('stock')
        # check if it has been created
        print(model)
        path = f"plots/{model}_{stock}_price_vs_cum_profit.png"
        # Attempt to regenerate the plot and calculate gains every time for fresh data
        plot_path, trading_gain, buy_and_hold_gain = get_graph(model, stock)
        
        if plot_path:
            # Serve the image as a static file from /plots
            return jsonify({
                "path": f"/plots/{os.path.basename(plot_path)}",
                "trading_gain_percent": trading_gain,
                "buy_and_hold_gain_percent": buy_and_hold_gain
            })
        else:
            # If get_graph returned None for path, it means an error occurred and was printed
            return jsonify({"error": "Could not generate graph or calculate gains. Check server logs."})

    @app.route('/similar_stocks')
    def similar_stocks_route():
        stock = request.args.get('stock')
        stocks = similar_stocks(stock)
        return jsonify({"stocks": stocks})

    @app.route('/plots/<filename>')
    def plot_files(filename):
        # Serve files from the plots directory
        return send_from_directory('plots', filename)

    @app.route('/frontend.html')
    def serve_frontend():
        return send_from_directory('.', 'frontend.html')

    app.run(debug=True, port=5001)