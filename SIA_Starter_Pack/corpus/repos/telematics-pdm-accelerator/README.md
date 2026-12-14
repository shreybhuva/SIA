# telematics-pdm-accelerator

Connected vehicle predictive maintenance accelerator (engagement ER-2041).

Streams CAN-bus telemetry from connected vehicles, detects component anomalies (battery, brakes,
powertrain) and raises predictive maintenance alerts that can be pushed to dealer service systems.
A React fleet health dashboard shows fleet status, alert detail and dealer hand-off.

## Components

| Folder | What it is |
| --- | --- |
| `ingestion/` | Python FastAPI service: Kafka consumer, anomaly scoring, alert API |
| `dashboard/` | React fleet health dashboard |
| `docs/` | Architecture notes |

## Quick start

```bash
docker compose up -d kafka timescaledb
cd ingestion && pip install -r requirements.txt && uvicorn app:app --reload
cd dashboard && npm install && npm run dev
```

## Data

The service expects telemetry messages on the `vehicle.telemetry.v1` topic with one message per vehicle per
second. See `ingestion/models.py` for the schema. Alerts are stored in TimescaleDB (`alerts` hypertable).

## Status

Used in the pilot with a European car maker (40,000 vehicles). Deployable with Docker Compose; Kubernetes
manifests are not included.
