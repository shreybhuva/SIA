import asyncpg

CREATE = """
CREATE TABLE IF NOT EXISTS alerts (
  created_at TIMESTAMPTZ NOT NULL,
  vin TEXT NOT NULL,
  component TEXT NOT NULL,
  anomaly_score DOUBLE PRECISION,
  window_min INT, window_max INT,
  recommended_action TEXT,
  dealer_status TEXT DEFAULT 'pending'
);
SELECT create_hypertable('alerts', 'created_at', if_not_exists => TRUE);
"""


async def connect(url: str):
    pool = await asyncpg.create_pool(url)
    async with pool.acquire() as c:
        await c.execute(CREATE)
    return pool


async def insert_alert(pool, a):
    async with pool.acquire() as c:
        await c.execute(
            "INSERT INTO alerts VALUES ($1,$2,$3,$4,$5,$6,$7,'pending')",
            a.created_at, a.vin, a.component, a.anomaly_score,
            a.failure_window_days[0], a.failure_window_days[1], a.recommended_action)


async def recent_alerts(pool, limit=100):
    async with pool.acquire() as c:
        return [dict(r) for r in await c.fetch(
            "SELECT * FROM alerts ORDER BY created_at DESC LIMIT $1", limit)]
