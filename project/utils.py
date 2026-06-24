# =========================
# utils.py
# =========================

import pandas as pd


def load_data(path):

    return pd.read_csv(path)


def normalize(df):

    return (
        (df - df.mean()) /
        (df.std() + 1e-8)
    )