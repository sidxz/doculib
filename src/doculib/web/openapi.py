"""The API's schema: FastAPI's, with the events of each NDJSON stream, which FastAPI cannot see
in a StreamingResponse. `python -m doculib.web.openapi` prints the contract (openapi.json)."""

import json
from typing import Any

from fastapi import FastAPI
from pydantic import TypeAdapter

from doculib.settings import Settings
from doculib.web.schemas import EVENTS, ErrorDetail
from doculib.web.site import Site


def openapi_with_events(app: FastAPI) -> dict[str, Any]:
    """FastAPI's schema with each stream's union of events, and the models in it, added to
    components.schemas, and the errors every operation can answer; built once and kept on
    app.openapi_schema."""
    if app.openapi_schema is not None:
        return app.openapi_schema
    schema = FastAPI.openapi(app)  # builds and keeps app.openapi_schema, which this extends
    components = schema.setdefault("components", {}).setdefault("schemas", {})
    for name, union in EVENTS.items():
        events = TypeAdapter(union).json_schema(
            ref_template="#/components/schemas/{model}", mode="serialization"
        )
        for model, model_schema in events.pop("$defs", {}).items():
            components.setdefault(model, model_schema)
        components[name] = events
    # FastAPI's own 422, where it adds one, stays: an explicit code outranks a range
    components["ErrorDetail"] = ErrorDetail.model_json_schema()
    error = {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorDetail"}}}
    for ops in schema["paths"].values():
        for op in ops.values():
            op["responses"]["4XX"] = {"description": "Refused; `detail` says why", "content": error}
            op["responses"]["5XX"] = {"description": "Failed; `detail` says why", "content": error}
    return schema


def contract() -> dict[str, Any]:
    """The whole API's schema: every flag on and sign-in off. A deployment's flags may leave
    parts of it unserved; GET /v1/me says which."""
    from doculib.web.app import create_app  # the app imports this module

    return create_app(Settings(_env_file=None), Site()).openapi()


def main() -> None:
    print(json.dumps(contract(), indent=2))


if __name__ == "__main__":
    main()
