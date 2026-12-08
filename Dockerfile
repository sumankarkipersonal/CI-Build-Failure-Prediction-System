# COM774 CW2 - container for the CI build-failure prediction API
#
# Build (from the project folder, after app/model has been downloaded in step 6):
#   docker build -t ci-build-predictor:1 .
# Run:
#   docker run -d -p 8000:8000 -e API_KEY=choose-a-key --name predictor ci-build-predictor:1
# Then open http://127.0.0.1:8000/docs

# 1. Small official Python image, same Python version as .venv311
FROM python:3.11-slim

# 2. Basic settings. MODEL_PATH and PREDICTION_LOG are read by app/main.py.
#    API_KEY is NOT set here: it is passed in at run time so it never sits inside the image.
#    WORKERS = number of API processes in the container. The load test showed one process
#    tops out at about 20 requests/second, so the default is 2; raise it on bigger machines
#    with  -e WORKERS=4  (each worker loads its own copy of the model).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/srv/app/model \
    PREDICTION_LOG=/srv/logs/predictions.jsonl \
    WORKERS=2
WORKDIR /srv

# 3. Install the exact package versions MLflow recorded when the model was trained
#    (app/model/requirements.txt), plus the two serving packages.
#    Copied on its own first, so Docker can reuse this slow layer when only code changes.
COPY app/model/requirements.txt /tmp/model-requirements.txt
RUN pip install --no-cache-dir -r /tmp/model-requirements.txt "fastapi>=0.110" "uvicorn>=0.29"

# 4. Copy the API code and the model
COPY app/ /srv/app/

# 5. Security: do not run as root
RUN useradd --create-home appuser && mkdir -p /srv/logs && chown -R appuser /srv
USER appuser

# 6. Docker checks the service every 30 seconds through /health
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

# 7. Start the API
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${WORKERS}"]
