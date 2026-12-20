from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .artifact import load_model, model_path


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    accommodates: int | None = Field(default=None, ge=1)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    bathrooms: float | None = Field(default=None, ge=0)
    minimum_nights: int | None = Field(default=None, ge=0)

    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)

    room_type: str | None = Field(default=None, min_length=1)
    property_type: str | None = Field(default=None, min_length=1)
    neighbourhood_cleansed: str | None = Field(default=None, min_length=1)


class Prediction(BaseModel):
    prediction: float


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model(model_path())
    yield


app = FastAPI(title="Прогноз цены объявления", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(listing: Listing) -> Prediction:
    model = app.state.model
    values = listing.model_dump(exclude_none=True)

    if values.keys().isdisjoint(model.feature_names_in_):
        raise HTTPException(422, "Передайте хотя бы один обучающий признак")

    frame = pd.DataFrame([values], columns=model.feature_names_in_, dtype=object)

    return Prediction(prediction=float(model.predict(frame)[0]))
