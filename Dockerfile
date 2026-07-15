# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY migrations ./migrations
RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_NO_CACHE_DIR=0 python -m pip install '.[postgres]'

COPY docker/entrypoint.sh /usr/local/bin/mosaic-entrypoint
RUN chmod +x /usr/local/bin/mosaic-entrypoint

RUN useradd --create-home --uid 10001 mosaic
USER mosaic
EXPOSE 8000

ENTRYPOINT ["mosaic-entrypoint"]
CMD ["uvicorn", "mosaic.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
