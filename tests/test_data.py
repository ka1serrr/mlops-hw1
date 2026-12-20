from io import BytesIO
from unittest.mock import patch

import pandas as pd

from listings.data import load_listings, split_listings


def test_s3_preserves_first_row_and_cleans_price(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/test.csv")
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://storage:9000")

    csv = (
        'listing_id,snapshot_date,price,room_type,accommodates\n'
        'a,2026-03-01,"$1,250.50",Entire home,2\n'
        'b,2026-03-01,,Private room,1\n'
    )
    with patch("listings.data.boto3.client") as factory:
        client = factory.return_value
        client.get_object.return_value = {"Body": BytesIO(csv.encode())}
        frame = load_listings()

    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="prepared/test.csv")
    assert factory.call_args.kwargs["endpoint_url"] == "http://storage:9000"
    assert frame["price"].tolist() == [1250.5]
    assert frame["listing_id"].tolist() == ["a"]


def test_split_keeps_test_listings_out_of_earlier_snapshots():
    data = pd.DataFrame([
        {"listing_id": str(i), "snapshot_date": date}
        for date in pd.date_range("2026-02-01", periods=4)
        for i in range(20)
    ])

    train, test = split_listings(data)

    assert test.snapshot_date.min() == data.snapshot_date.max()
    assert train.snapshot_date.max() < test.snapshot_date.min()
    assert set(train.listing_id).isdisjoint(test.listing_id)
    pd.testing.assert_frame_equal(test, split_listings(data)[1])
