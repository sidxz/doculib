# doculib's API: one image, run by compose as `doculib-api`. After docu-store/services/Dockerfile.
FROM python:3.12-slim

# libgl1 and libglib2.0-0: opencv, which Docling's layout and OCR models import
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH=/app/.venv/bin:$PATH \
    HOME=/tmp DOCULIB_DATA=/app/data

# dependencies layer: reruns only when pyproject.toml or uv.lock change. uv's download cache
# (HOME=/tmp, so /tmp/.cache/uv) is a build cache, kept out of the image: 7 GB of wheels.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/tmp/.cache/uv uv sync --frozen --no-dev --no-install-project

COPY src/ src/
RUN --mount=type=cache,target=/tmp/.cache/uv uv sync --frozen --no-dev

# a fresh named volume takes its owner from the image: doculib-fastembed must be writable by 1002
RUN mkdir -p /cache/fastembed && chown 1002:1002 /cache/fastembed

# compose runs it as 1002:1002 (the workstation's user); `data/` is bind-mounted over /app/data
EXPOSE 8100
CMD ["doculib", "serve", "--host", "0.0.0.0", "--port", "8100"]
