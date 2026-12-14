import { sendToDealer } from "../api";

export default function AlertDetail({ alert, onClose }) {
  return (
    <aside className="detail">
      <h2>Alert detail - {alert.vin}</h2>
      <p>Component: {alert.component}</p>
      <p>Anomaly score: {alert.anomaly_score}</p>
      <p>Predicted failure window: {alert.window_min} to {alert.window_max} days</p>
      <p>Recommended action: {alert.recommended_action}</p>
      <button onClick={() => sendToDealer(alert.vin, "DLR-001")}>Send to dealer</button>
      <button onClick={onClose}>Close</button>
    </aside>
  );
}
