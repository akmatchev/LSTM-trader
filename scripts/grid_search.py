import argparse, itertools, csv, os, datetime
import pandas as pd
from tests.backtest import Backtest
from models.correlation_model import CorrelationModel
from models.sentiment_model import SentimentModel
from models.trading_signal_model import TradingSignalModel
from main import load_stock_data, load_sentiment_data

"""
Grid Search over TradingSignalModel hyper-parameters.

Example usage:
    python scripts/grid_search.py --tickers AAPL,MSFT,TSLA --start 2024-01-01 --end 2025-01-01 --grid "alpha=0.05,0.1;gamma=0.8,0.9;epsilon=0.05,0.1;corr_threshold=0.6,0.7"
"""

def parse_grid(grid_str):
    """alpha=0.1,0.2;gamma=0.8,0.9  -> dict{name:[vals]}"""
    result = {}
    for chunk in grid_str.split(';'):
        k,v = chunk.split('=')
        result[k.strip()] = [float(x) for x in v.split(',')]
    return result


def main(args):
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    tickers = [t.strip().upper() for t in args.tickers.split(',') if t]
    stock_df = load_stock_data(tickers, args.start, args.end, None)
    sent_df  = load_sentiment_data(None)

    grid = parse_grid(args.grid)
    keys, vals = zip(*grid.items())

    csv_path = os.path.join(outdir, f"grid_metrics_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    with open(csv_path,'w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(list(keys) + ['Sharpe','Sortino','Return%'])

        for combo in itertools.product(*vals):
            bt = Backtest(stock_df, sent_df, initial_cash=10000, time_horizon=args.horizon)
            bt.run()
            m = bt.performance_metrics()
            writer.writerow(list(combo) + [round(m['Sharpe Ratio'],3), round(m['Sortino Ratio'],3), round(m['Return Percentage'],2)])
            hp = dict(zip(keys, combo))
            print("✓", hp, "-> Sharpe", m['Sharpe Ratio'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tickers', default='AAPL,TSLA')
    p.add_argument('--start', default='2024-01-01')
    p.add_argument('--end',   default='2025-01-01')
    p.add_argument('--horizon', default='daily', choices=['intraday','daily','weekly','monthly'])
    p.add_argument('--grid', required=True, help='semicolon‑separated key=comma list')
    p.add_argument('--outdir', default='grid_outputs')
    args = p.parse_args()
    main(args)
