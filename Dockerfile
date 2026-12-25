# Pinned by digest, so every build starts from exactly the same image.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
WORKDIR /app

# Libraries come first: this slow step is reused until requirements.txt changes.
COPY requirements.txt ./
RUN pip install --require-hashes -r requirements.txt

COPY pyproject.toml ./
COPY broker ./broker
RUN pip install --no-deps .
COPY data ./data


# Run the tests inside the image: docker build --target test .
FROM base AS test
COPY requirements-dev.txt ./
RUN pip install --require-hashes -r requirements-dev.txt
COPY tests ./tests
RUN python -m pytest -q -p no:cacheprovider


FROM base AS service
RUN useradd --uid 10001 --no-create-home broker && install -d -o broker /data
USER broker
ENV BROKER_DB_PATH=/data/broker.db
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]
# Exactly one process: the state is in memory, so two copies would disagree.
CMD ["uvicorn", "broker.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
