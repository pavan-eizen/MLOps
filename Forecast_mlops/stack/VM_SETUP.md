# Run the pipeline on a VM that stays up

Goal: MLflow, MinIO and the monitoring tools run on one Linux VM, and the weekly GitHub workflow runs on a
**runner installed on that same VM**. Everything then talks over `localhost`, nothing is exposed to the internet,
and no password-less MLflow is ever public.

Status: the compose file and the workflows are written but **not yet run on a real VM** (no Docker on the author's Mac).
Expect to fix small things on the first run.

## 1. The VM
- Linux (Ubuntu 22.04+), 2 vCPU, 8 GB RAM, 50 GB disk is enough for this project.
- Install Docker + the compose plugin, `git`, `python3.12` and the AWS CLI v2 (`aws --version`).
- Keep it patched; it holds the registry and the data. Back up the two Docker volumes (`pg`, `minio`).

## 2. Start the services
```bash
git clone <this repo> && cd <repo>/Forecast_mlops/stack
cat > .env <<'EOF'
MINIO_USER=<choose a user>
MINIO_PASSWORD=<choose a long password>
PG_PASSWORD=<choose a password>
EOF
docker compose up -d
docker compose ps          # everything Up; minio-init exits after creating the buckets
```
- Buckets created: `mlflow-artifacts` (model files) and `forecast-data` (weekly files).
- All ports are bound to `127.0.0.1` on purpose. Reach Grafana/MLflow from your laptop with an SSH tunnel:
  `ssh -L 3000:127.0.0.1:3000 -L 5001:127.0.0.1:5001 <vm>`.
- Do not commit `.env`.

## 3. Install the GitHub runner on the VM
Repo -> Settings -> Actions -> Runners -> New self-hosted runner (Linux). Run the commands GitHub shows, then install it
as a service so it survives reboots (`sudo ./svc.sh install && sudo ./svc.sh start`).
**Make the repo private first.** A self-hosted runner on a public repo can be made to run strangers' code.

## 4. GitHub settings
Settings -> Secrets and variables -> Actions

| Kind | Name | Value |
|---|---|---|
| Secret | `AWS_ACCESS_KEY_ID` | the `MINIO_USER` |
| Secret | `AWS_SECRET_ACCESS_KEY` | the `MINIO_PASSWORD` |
| Secret | `MLFLOW_S3_ENDPOINT_URL` | `http://127.0.0.1:9000` |
| Secret | `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5001` |
| Secret | `PUSHGATEWAY_URL` | `http://127.0.0.1:9091` |
| Variable | `DATA_S3_URI` | `s3://forecast-data/prod` |
| Variable | `WEEKLY_RUNNER` | `self-hosted` |
| Environment | `retrain-approval` | add the people who approve a retrain |

## 5. Seed it once, then test
1. Actions -> **bootstrap** -> Run workflow. It trains v1, freezes golden v1, runs the gate, forecasts week 121 and uploads
   `sales.csv`, `golden/` and `predictions/` to the bucket. It refuses to run twice.
2. Check: MLflow shows `weekly_forecast` v1 with alias `champion`; `forecast-data/prod/` has the files.
3. Put the next week's `sales.csv` (history through week 121 incl. actuals) and `plan_next.csv` (plan for week 122) in
   `forecast-data/prod/`, then Actions -> **weekly** -> Run workflow.
4. Look at Grafana and the Prometheus alerts. If the monitor recommends a retrain, the **retrain** job waits for approval.

## 6. Still yours to provide
- Something that puts `sales.csv` and `plan_next.csv` into the bucket every week (your source system).
- A real alert destination in `stack/docker/alertmanager.yml` (email or Slack); it is a placeholder now.
- Company approval for where the code, data and secrets live.
