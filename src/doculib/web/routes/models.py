"""GET /models, for the page's settings panel."""

from typing import Any

from fastapi import APIRouter

from doculib.config import DROP, EFFORT, PRICE, ROUTES, STEP_MODELS, served_on
from doculib.web.deps import SettingsDep
from doculib.web.schemas import ModelsAnswer

router = APIRouter()


@router.get("/models", response_model=ModelsAnswer, response_model_exclude_unset=True)
def models_endpoint(settings: SettingsDep) -> dict[str, Any]:
    """The models a request may choose, their price, and the server's settings."""
    return {
        "models": [
            {"id": m, "usd_per_million": dict(zip(("input", "output"), PRICE[m], strict=True))}
            for m in EFFORT
        ],
        "steps": STEP_MODELS,
        "routes": {r: {step: list(served_on(r, step)) for step in STEP_MODELS} for r in ROUTES},
        "defaults": {
            "claim": settings.claim_model,
            "judge": settings.judge_model,
            "summary": settings.summary_model,
            "review": settings.review_model,
            "jev_threshold": DROP and DROP[0],
        },
    }
