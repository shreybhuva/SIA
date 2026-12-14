const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

export async function fetchAlerts() {
  const r = await fetch(`${BASE}/alerts?limit=200`);
  return r.json();
}

export async function sendToDealer(vin, dealerId) {
  const r = await fetch(`${BASE}/alerts/${vin}/dealer?dealer_id=${dealerId}`, { method: "POST" });
  return r.json();
}
