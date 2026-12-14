"""Telemetry ingestion and alert API for the fleet health dashboard."""
import asyncio
import json
import os
from datetime import datetime, timezone

from aiokafka import AIOKafkaConsumer
from fastapi import FastAPI

import db
from anomaly import ComponentScorer, failure_window, RECOMMENDATIONS
from models import Alert, TelemetryMessage

TOPIC = "vehicle.telemetry.v1"
THRESHOLD = 0.75
app = FastAPI(title="Fleet Health API")
scorer = ComponentScorer()


@app.on_event("startup")
async def startup():
    app.state.pool = await db.connect(os.environ["DATABASE_URL"])
    asyncio.create_task(consume())


async def consume():
    consumer = AIOKafkaConsumer(TOPIC, bootstrap_servers=os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"))
    await consumer.start()
    async for record in consumer:
        msg = TelemetryMessage(**json.loads(record.value))
        for component, score in scorer.update(msg.vin, msg.model_dump()):
            if score >= THRESHOLD:
                alert = Alert(vin=msg.vin, component=component, anomaly_score=round(score, 2),
                              failure_window_days=failure_window(score),
                              recommended_action=RECOMMENDATIONS[component],
                              created_at=datetime.now(timezone.utc))
                await db.insert_alert(app.state.pool, alert)


@app.get("/alerts")
async def alerts(limit: int = 100):
    return await db.recent_alerts(app.state.pool, limit)


@app.post("/alerts/{vin}/dealer")
async def push_to_dealer(vin: str, dealer_id: str):
    """Push an alert to the dealer service system (stubbed in the accelerator)."""
    return {"vin": vin, "dealer_id": dealer_id, "status": "sent"}
