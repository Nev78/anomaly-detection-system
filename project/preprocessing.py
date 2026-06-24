# =========================
# preprocessing.py
# =========================

from utils import load_data, normalize
import pandas as pd


def preprocess(path):

    path.seek(0)

    df = load_data(path)

    # =========================
    # LABEL
    # =========================

    if "label" in df.columns:

        y = df["label"].values

        df = df.drop(
            columns=["label"]
        )

    else:

        y = None

    # =========================
    # CATEGORICAL FEATURES
    # =========================

    cat_cols = df.select_dtypes(
        include=['object']
    ).columns

    num_cols = df.select_dtypes(
        include=['float64', 'int64']
    ).columns

    # one-hot encoding
    df_cat = pd.get_dummies(
        df[cat_cols]
    )

    # numeric
    df_num = df[num_cols].fillna(0)

    # combine
    df = pd.concat(
        [df_num, df_cat],
        axis=1
    )

    # normalize
    df = normalize(df)

    return df, y