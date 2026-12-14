import { useEffect, useState } from "react";
import { fetchAlerts } from "./api";
import FleetOverview from "./components/FleetOverview";
import AlertDetail from "./components/AlertDetail";

export default function App() {
  const [alerts, setAlerts] = useState([]);
  const [selected, setSelected] = useState(null);
  useEffect(() => { fetchAlerts().then(setAlerts); }, []);
  return (
    <main className="app">
      <h1>Fleet Health</h1>
      <FleetOverview alerts={alerts} onSelect={setSelected} />
      {selected && <AlertDetail alert={selected} onClose={() => setSelected(null)} />}
    </main>
  );
}
