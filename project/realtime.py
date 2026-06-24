# =========================
# realtime.py
# =========================

import time


def stream_data(
    X,
    batch_size=50
):

    for i in range(
        0,
        len(X),
        batch_size
    ):

        yield X[i:i + batch_size]

        time.sleep(0.1)