from io import BytesIO
from unittest.mock import call, patch

import pandas as pd
import pytest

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

    expected = call(Bucket="test-bucket", Key="prepared/test.csv")
    if client.get_object.call_args_list != [expected]:
        pytest.fail(f"Неверные запросы к S3 {client.get_object.call_args_list}")

    if factory.call_args.kwargs["endpoint_url"] != "http://storage:9000":
        pytest.fail("Клиент S3 не использовал адрес из S3_ENDPOINT_URL")

    rows = frame[["listing_id", "price"]].values.tolist()
    if rows != [["a", 1250.5]]:
        pytest.fail(f"После очистки CSV ожидали одно объявление a с ценой 1250.50, получили {rows}")


def test_split_keeps_test_listings_out_of_earlier_snapshots():
    data = pd.DataFrame([
        {"listing_id": str(i), "snapshot_date": date}
        for date in pd.date_range("2026-02-01", periods=4)
        for i in range(20)
    ])

    train, test = split_listings(data)

    if test.snapshot_date.min() != data.snapshot_date.max():
        pytest.fail("В контрольную выборку попали объявления из старых снимков")

    if train.snapshot_date.max() >= test.snapshot_date.min():
        pytest.fail("Обучающие снимки должны быть старше контрольного")

    overlap = set(train.listing_id) & set(test.listing_id)
    if overlap:
        pytest.fail(f"В обе выборки попали объявления {overlap}")

    _, repeated = split_listings(data)
    if not test.equals(repeated):
        pytest.fail("При повторном разбиении изменилась контрольная выборка")
