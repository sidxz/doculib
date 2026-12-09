"""GET and PUT /budget: the signed-in person's own budget, and what their keys paid for in its
period. Only they see it; deps.get_keys stops their paid work once it is reached."""

from typing import Any

from fastapi import APIRouter

from doculib import budget
from doculib.web.deps import DbDep, Viewer
from doculib.web.schemas import Budget, BudgetIn

router = APIRouter()


@router.get("/budget", response_model=Budget)
def get_budget(viewer: Viewer, db: DbDep) -> dict[str, Any]:
    return budget.status(db, viewer)


@router.put("/budget", response_model=Budget)
def put_budget(body: BudgetIn, viewer: Viewer, db: DbDep) -> dict[str, Any]:
    """Keeps the budget, or removes it when usd is null; answers as GET does."""
    budget.save(db, viewer, body.usd, body.reset, body.tz)
    return budget.status(db, viewer)
