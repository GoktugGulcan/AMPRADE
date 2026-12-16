import React from 'react';

export default function StatusPill({ state }) {
  if (!state) return <span className="pill"><span className="dot" />loading</span>;
  const flags = state.flags || {};
  const open  = Object.keys(state.open_positions || {}).length;

  if (flags.kill_switch_active) {
    return <span className="pill kill"><span className="dot" />KILL SWITCH</span>;
  }
  if (flags.shock_mode_active) {
    return <span className="pill warn"><span className="dot" />SHOCK MODE</span>;
  }
  if (state.agent_running) {
    if (open > 0) {
      return <span className="pill on"><span className="dot" />In Position ({open})</span>;
    }
    // Agent is alive but no signal yet — accurate label avoids "is it broken?"
    return <span className="pill on"><span className="dot" />Watching market</span>;
  }
  return <span className="pill"><span className="dot" />Agent Stopped</span>;
}
