"""Online scoring service: features come from the online store, the model is the one trained on the offline store."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .store import FEATURES, online_features
from .training import EXPOSURE, FrequencyModel


class ScoreRequest(BaseModel):
    customer_id: int


class ScoreResponse(BaseModel):
    customer_id: int
    annual_frequency: float
    expected_claims_next_3m: float
    features: dict[str, float]


def create_app(store, model: FrequencyModel) -> FastAPI:
    app = FastAPI(title="Claim frequency scoring", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        df = online_features(store, [req.customer_id])
        if df[FEATURES].isna().any(axis=None):
            raise HTTPException(status_code=404, detail=f"no complete online features for customer {req.customer_id}")
        freq = float(model.annual_frequency(df)[0])
        return ScoreResponse(customer_id=req.customer_id, annual_frequency=freq, expected_claims_next_3m=freq * EXPOSURE,
                             features={f: float(df[f].iloc[0]) for f in FEATURES})

    return app
