# Monitoring stack (no Docker needed)

    stack/up.sh        start everything (127.0.0.1 only)      stack/down.sh   stop what up.sh started
    stack/demo.sh setup        reset + train a good model + healthy weeks 121-124
    stack/demo.sh week 125     run one more week live (125-128 carry the -30% demand drop)
    python stack/label_review.py --week 128 --predictions stack/data/demo/work/predictions --data stack/data/demo/work/hist_actual.csv

| Tool | Here | With Docker (`stack/docker-compose.yml`) |
|---|---|---|
| MLflow | real, :5001 | real |
| Prometheus / Pushgateway / Grafana | real binaries (stack/bin) | real |
| Label Studio | real, own Python 3.11 venv (stack/ls-venv), :8080 | real |
| Alertmanager | real, :9093. Alerts go to a local webhook (`stack/alert_receiver.py` -> `stack/data/alerts.log`); swap in email/Slack in `stack/alertmanager/alertmanager.yml` | real, receiver to configure |
| MinIO | **stand-in**: moto S3 on :9010 (in memory; MinIO no longer ships binaries) | real MinIO |
| Postgres | **stand-in**: SQLite (stack/data/mlflow.db) | real Postgres |

Port 9000 is taken by another program on this Mac, which is why the S3 stand-in uses 9010.
Because the S3 stand-in is in memory, up.sh drops the registry whenever it starts fresh; run demo.sh again afterwards.
First time only, enable legacy API tokens in Label Studio so the script can call it (stored in stack/data/ls):
    LABEL_STUDIO_BASE_DATA_DIR=stack/data/ls stack/ls-venv/bin/label-studio shell   # then set org.jwt.legacy_api_tokens_enabled = True and save
Logins: Grafana admin/admin (anonymous viewing on), Label Studio admin@example.com / admin12345. Demo credentials only.
