import json

from .artifact import model_path, save_model
from .data import load_listings, split_listings
from .model import fit_pipeline, metrics


def main():
    train, test = split_listings(load_listings())

    model = fit_pipeline(train)

    predictions = model.predict(test[model.feature_names_in_])
    scores = metrics(test.price, predictions)

    path = model_path()
    save_model(model, path)

    print(json.dumps({
        "train_rows": len(train),
        "test_rows": len(test),
        **scores,
        "model": str(path),
    }))


if __name__ == "__main__":
    main()
