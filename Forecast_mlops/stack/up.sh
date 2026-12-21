#!/bin/bash
# Start the monitoring stack natively (no Docker). Everything binds to 127.0.0.1; state lives in stack/data.
cd "$(dirname "$0")"; S=$PWD; ROOT=$(dirname "$S"); PY=$ROOT/.venv/bin
mkdir -p data/logs data/pids data/prom data/grafana data/pushgw
export AWS_ACCESS_KEY_ID=minio AWS_SECRET_ACCESS_KEY=minio123 AWS_DEFAULT_REGION=us-east-1 MLFLOW_S3_ENDPOINT_URL=http://127.0.0.1:9010
start() { name=$1; shift; if [ -f data/pids/$name.pid ] && kill -0 $(cat data/pids/$name.pid) 2>/dev/null; then echo "$name already running"; return; fi
          nohup "$@" > data/logs/$name.log 2>&1 & echo $! > data/pids/$name.pid; echo "started $name (pid $!)"; }

sed "s#STACK_DIR#$S#" grafana/provisioning/dashboards/d.yml.tmpl > grafana/provisioning/dashboards/d.yml   # machine-specific, not committed
start s3        $PY/moto_server -H 127.0.0.1 -p 9010                       # S3 stand-in for MinIO
sleep 2
$PY/python - <<PYEOF
import boto3
s3 = boto3.client("s3", endpoint_url="http://127.0.0.1:9010", config=__import__("botocore.config").config.Config(connect_timeout=5, read_timeout=5, retries={"max_attempts": 1}))
if "mlflow-artifacts" not in [b["Name"] for b in s3.list_buckets()["Buckets"]]: s3.create_bucket(Bucket="mlflow-artifacts")
PYEOF
# the S3 stand-in (moto) keeps artifacts in memory, so a fresh start means an empty bucket: drop the registry that pointed at it
if ! kill -0 $(cat data/pids/mlflow.pid 2>/dev/null) 2>/dev/null; then rm -f data/mlflow.db; fi
start mlflow    $PY/mlflow server --host 127.0.0.1 --port 5001 --backend-store-uri sqlite:///$S/data/mlflow.db \
                --artifacts-destination s3://mlflow-artifacts --serve-artifacts
start pushgw    $S/bin/pushgateway-*/pushgateway --web.listen-address=127.0.0.1:9091 --persistence.file=$S/data/pushgw/state
start receiver $PY/python $S/alert_receiver.py
start alertmgr  $S/bin/alertmanager-*/alertmanager --config.file=$S/alertmanager/alertmanager.yml --storage.path=$S/data/alertmgr --web.listen-address=127.0.0.1:9093
start prom      $S/bin/prometheus-*/prometheus --config.file=$S/prometheus/prometheus.yml --storage.tsdb.path=$S/data/prom \
                --web.listen-address=127.0.0.1:9090
start grafana   env GF_PATHS_PROVISIONING=$S/grafana/provisioning GF_PATHS_DATA=$S/data/grafana GF_PATHS_LOGS=$S/data/logs \
                GF_SERVER_HTTP_ADDR=127.0.0.1 GF_SERVER_HTTP_PORT=3000 GF_AUTH_ANONYMOUS_ENABLED=true GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer \
                $S/bin/grafana-v*/bin/grafana server --homepath $S/bin/grafana-v11.3.0
start labelstudio env LABEL_STUDIO_BASE_DATA_DIR=$S/data/ls LABEL_STUDIO_USERNAME=admin@example.com LABEL_STUDIO_PASSWORD=admin12345 \
                LABEL_STUDIO_USER_TOKEN=forecast-demo-token LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK=true \
                $S/ls-venv/bin/label-studio start --host 127.0.0.1 --port 8080 --no-browser
echo; echo "MLflow    http://127.0.0.1:5001   (artifacts -> S3 stand-in :9010)"
echo "Pushgw    http://127.0.0.1:9091   Prometheus http://127.0.0.1:9090   Alertmanager http://127.0.0.1:9093 (alerts -> stack/data/alerts.log)   Grafana http://127.0.0.1:3000 (admin/admin)   Label Studio http://127.0.0.1:8080 (admin@example.com / admin12345)"
echo "use:  export MLFLOW_TRACKING_URI=http://127.0.0.1:5001 PUSHGATEWAY_URL=http://127.0.0.1:9091 AWS_ACCESS_KEY_ID=minio AWS_SECRET_ACCESS_KEY=minio123 MLFLOW_S3_ENDPOINT_URL=http://127.0.0.1:9010"
