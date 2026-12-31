"""Serve the same aggregate snapshot as the static site. No training at startup."""

import json
from typing import Annotated, Literal

from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles

from .data import ROOT

SITE = ROOT / "docs"
REPORT = json.loads((SITE / "report.json").read_text(encoding="utf8"))
app = FastAPI(
    title="Attrition Lab", version="1.0.0", docs_url="/api/docs", redoc_url=None
)


@app.get("/api/health")
def health():
    return {"status": "ok", "sample_size": REPORT["test"], "seed": REPORT["seed"]}


@app.get("/api/metrics")
def metrics(
    model: Literal["logistic", "forest"] = "logistic",
    threshold: Annotated[int | None, Query(ge=0, le=100)] = None,
):
    """Inspect a held-out operating point. Omit threshold to use the training-fold choice."""
    summary = REPORT["models"][model]
    cutoff = summary["cutoff"] if threshold is None else threshold
    return {
        "model": model,
        "selected_threshold": summary["cutoff"],
        "average_precision": summary["ap"],
        **summary["points"][cutoff],
    }


app.mount("/", StaticFiles(directory=SITE, html=True), name="dashboard")
