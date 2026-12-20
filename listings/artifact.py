import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile


def model_path():
    return Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    temp_path = Path(temp.name)

    try:
        with temp:
            pickle.dump(model, temp, protocol=pickle.HIGHEST_PROTOCOL)

        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_model(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)
