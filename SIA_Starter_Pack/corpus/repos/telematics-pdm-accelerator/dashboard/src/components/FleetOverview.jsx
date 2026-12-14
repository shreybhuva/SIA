export default function FleetOverview({ alerts, onSelect }) {
  const byComponent = alerts.reduce((acc, a) => ({ ...acc, [a.component]: (acc[a.component] || 0) + 1 }), {});
  return (
    <section>
      <div className="kpis">
        <div>Open health alerts: {alerts.length}</div>
        {Object.entries(byComponent).map(([c, n]) => <div key={c}>{c}: {n}</div>)}
      </div>
      <table>
        <thead><tr><th>VIN</th><th>Component</th><th>Score</th><th>Window (days)</th></tr></thead>
        <tbody>
          {alerts.map((a) => (
            <tr key={a.vin + a.created_at} onClick={() => onSelect(a)}>
              <td>{a.vin}</td><td>{a.component}</td><td>{a.anomaly_score}</td>
              <td>{a.window_min}-{a.window_max}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
