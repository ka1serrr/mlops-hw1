import math
import os
from contextlib import closing

import boto3
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import GroupShuffleSplit

from .schema import CATEGORICAL, FEATURES, NUMERIC, SEED


def prepare_listings(frame):
    frame = frame.copy()
    frame.columns = frame.columns.str.strip().str.lower()

    required = {"listing_id", "snapshot_date", "price"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"В CSV отсутствуют поля: {sorted(missing)}")

    features = [name for name in FEATURES if name in frame]
    if not features:
        raise ValueError(f"Нужно хотя бы одно поле из {FEATURES}")

    price = frame["price"].astype("string").str.replace(r"[$,\s]", "", regex=True)
    frame["price"] = pd.to_numeric(price, errors="coerce")

    frame["snapshot_date"] = pd.to_datetime(
        frame["snapshot_date"], errors="coerce", utc=True, format="mixed"
    ).dt.normalize()

    frame["listing_id"] = frame["listing_id"].astype("string").str.strip().replace("", pd.NA)

    for name in set(NUMERIC).intersection(features):
        frame[name] = pd.to_numeric(frame[name], errors="coerce").replace([np.inf, -np.inf], np.nan)

    for name in set(CATEGORICAL).intersection(features):
        values = frame[name].astype("string").str.strip().replace("", pd.NA)
        frame[name] = values.to_numpy(dtype=object, na_value=np.nan)

    frame = frame.dropna(subset=["listing_id", "snapshot_date", "price"]).dropna(
        subset=features, how="all"
    )

    frame = frame.loc[np.isfinite(frame.price) & (frame.price > 0)]

    return frame[["listing_id", "snapshot_date", "price", *features]].drop_duplicates(
        ["listing_id", "snapshot_date"], keep="last"
    ).reset_index(drop=True)


def load_listings():
    load_dotenv(".env", override=False)

    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )

    response = client.get_object(
        Bucket=os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        Key=os.getenv("S3_KEY", "prepared/listings.csv"),
    )

    with closing(response["Body"]) as stream:
        return prepare_listings(pd.read_csv(stream, dtype=str))


def split_listings(frame):
    """Test on the newest snapshot and keep every test listing out of training."""
    if frame.listing_id.nunique() < 2:
        raise ValueError("Для разбиения нужны минимум два разных listing_id")

    latest = frame.snapshot_date.max()
    current = frame[frame.snapshot_date == latest]
    history = frame[frame.snapshot_date < latest]

    if history.empty:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        train, test = next(splitter.split(frame, groups=frame.listing_id))

        return frame.iloc[train].copy(), frame.iloc[test].copy()

    current_ids = set(current.listing_id)
    previous_ids = set(history.listing_id)
    returning = sorted(current_ids & previous_ids)

    reserve = min(math.ceil(0.2 * len(returning)), history.listing_id.nunique() - 1)
    rng = np.random.default_rng(SEED)

    held_out = current_ids - previous_ids
    held_out.update(rng.choice(returning, size=reserve, replace=False))

    train = history[~history.listing_id.isin(held_out)]
    test = current[current.listing_id.isin(held_out)]

    if train.empty or test.empty:
        raise ValueError("Недостаточно независимых объявлений для проверки на последнем снимке")

    return train.copy(), test.copy()
