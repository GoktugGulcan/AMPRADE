import React, { useState } from 'react';
import { api } from '../api/client.js';

export default function AgentControls({ running, onChange }) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);

  async function toggle() {
    setBusy(true);
    setErr(null);
    try {
      const res = running ? await api.stopAgent() : await api.startAgent();
      if (!res.ok) setErr(res.msg);
      onChange?.();
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ padding: '8px 4px' }}>
      <button
        className={running ? 'danger' : 'primary'}
        disabled={busy}
        onClick={toggle}
        style={{ width: '100%' }}
      >
        {busy ? '…' : running ? 'STOP AGENT' : 'START AGENT'}
      </button>
      {err && <div style={{ color: 'var(--red)', fontSize: 11, marginTop: 6 }}>{err}</div>}
    </div>
  );
}
