import os
import pandas as pd
from tabulate import tabulate

def print_directional_accuracy_table():
    """
    Reads the combined directional accuracy CSV from ../output,
    formats it as a nice table using tabulate, and prints it.
    """
    # Determine path to all_models_directional_accuracy.csv
    base_dir = os.path.dirname(__file__)            # utils/
    output_dir = os.path.abspath(os.path.join(base_dir, "..", "output"))
    csv_path = os.path.join(output_dir, "all_models_directional_accuracy.csv")

    # Load into DataFrame
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cannot find {csv_path}")
    df = pd.read_csv(csv_path)

    # Use tabulate to format
    table = tabulate(
        df,
        headers="keys",
        tablefmt="grid",
        floatfmt=".3f",
        showindex=False
    )

    print(table)
  
if __name__ == "__main__":
    print_directional_accuracy_table()
