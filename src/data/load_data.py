import pandas as pd

def load_data(file_path: str, encoding: str = "latin-1") -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    return pd.read_csv(file_path, encoding=encoding)
