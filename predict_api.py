"""Scenario service for the frozen 2025 Ridge model. Values in EUR millions."""
import json
import time
from collections import Counter
from math import log, exp
from pathlib import Path
from typing import Literal
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="TransferIQ | June 2025 scenario lab")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://jasonbinong.github.io"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)
model = json.loads(Path(__file__).with_name("shap.json").read_bytes())["2025"]
leagues = ["L1","FR1","IT1","GB1","ES1"]
roles = ["Centre-Forward","Left Winger","Right Winger","Second Striker","Attacking Midfield"]

class Scenario(BaseModel):
    age: int = Field(ge=18, le=25)
    cost: float = Field(ge=.001, le=300)
    minutes: int = Field(ge=900, le=5000)
    ga: float = Field(ge=0, le=5, description="Goals plus assists per 90 minutes")
    league: Literal["L1","FR1","IT1","GB1","ES1"]
    role: Literal["Centre-Forward","Left Winger","Right Winger","Second Striker","Attacking Midfield"]

@app.post("/predict")
def predict(row: Scenario):
    x = [log(row.cost), row.age, log(row.minutes), row.ga]
    x.extend(row.league == l for l in leagues)
    x.extend(row.role == r for r in roles)
    terms = [(v-m)*w/s for v,m,w,s in zip(x,model["mean"],model["weights"],model["scale"],strict=True)]
    values = terms[:4] + [sum(terms[4:9]), sum(terms[9:])]
    return {"model_year":2025, "forecast_eur_m":round(row.cost*exp(model["base"]+sum(values)),3),
            "base_log_growth":model["base"], "shap_log_growth":dict(zip(model["effects"],values,strict=True))}

# Aggregate counts for one worker. No request bodies or player identifiers.
counts = Counter()
duration = 0.0

@app.middleware("http")
async def measure(request, call_next):
    global duration
    if request.url.path != "/predict":
        return await call_next(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        counts[f"{status // 100}xx"] += 1
        duration += time.perf_counter() - start

@app.get("/health")
def health():
    return {"status": "ok", "model": "ridge", "year": 2025}

@app.get("/metrics")
async def metrics():
    return {"requests": dict(counts), "total_seconds": duration}
