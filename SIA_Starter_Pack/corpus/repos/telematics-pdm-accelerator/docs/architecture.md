# Architecture

Vehicle gateway (CAN-bus, 1 Hz) -> Kafka (`vehicle.telemetry.v1`) -> ingestion service (FastAPI) ->
anomaly scoring -> TimescaleDB `alerts` -> React dashboard and dealer push API.

The lakehouse and feature store used in the customer pilot are not part of this repository.
