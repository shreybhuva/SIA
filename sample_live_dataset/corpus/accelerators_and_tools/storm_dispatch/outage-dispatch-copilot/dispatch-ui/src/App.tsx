import React from "react";

export function ControlRoomApp() {
  const fetchSubstationRisk = async (gridId: string) => {
    const res = await fetch(`/api/v1/substation/${gridId}/risk`);
    return res.json();
  };

  return (
    <main>
      <h1>GridSense Control Room — Live Storm Dispatch</h1>
      <p>Live substation fault prioritization and switching crew routing.</p>
    </main>
  );
}
