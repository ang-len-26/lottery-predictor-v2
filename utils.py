import pandas as pd

def get_max_number_for_date(date: pd.Timestamp) -> int:
    if date <= pd.Timestamp("1997-08-31"):
        return 36
    elif date <= pd.Timestamp("1998-02-28"):
        return 40
    elif date <= pd.Timestamp("2000-06-30"):
        return 43
    elif date <= pd.Timestamp("2022-01-31"):
        return 45
    elif date <= pd.Timestamp("2023-06-30"):
        return 46
    elif date <= pd.Timestamp("2024-07-31"):
        return 48
    else:
        return 50
