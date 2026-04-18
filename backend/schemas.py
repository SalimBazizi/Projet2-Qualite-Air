from typing import List
from pydantic import BaseModel


class PollutionInput(BaseModel):
    Temperature: float
    Humidity: float
    PM2_5: float
    PM10: float
    NO2: float
    SO2: float
    CO: float
    Proximite_zones_industrielles: float
    Densite_population: float


class PredictionRequest(BaseModel):
    model_name: str
    data: PollutionInput


class TrainRequest(BaseModel):
    models: List[str] = []