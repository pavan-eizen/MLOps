# Serving image: the FastAPI forecast service. The MODEL is not baked in - it is loaded from the registry's `champion` alias,
# so promoting a new champion needs no new image (POST /api/reload or restart picks it up).
#   docker build -t weekly-forecast-api .
#   docker run -p 8000:8000 -e MLFLOW_TRACKING_URI=http://host:5001 -e MLFLOW_S3_ENDPOINT_URL=... -e AWS_ACCESS_KEY_ID=... \
#              -e AWS_SECRET_ACCESS_KEY=... -v $PWD/work:/app/work weekly-forecast-api
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt boto3
COPY common ./common
COPY features ./features
COPY inference ./inference
COPY ingestion ./ingestion
COPY monitoring ./monitoring
COPY promotion ./promotion
COPY training ./training
COPY validation ./validation
COPY serving ./serving
ENV HOST=0.0.0.0 PORT=8000 PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health')"
CMD ["python", "-m", "serving.app"]
