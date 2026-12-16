import React, { useEffect, useState } from 'react';
import { api } from '../api/client.js';

const NUMERIC_FIELDS = [
  ['z_threshold',         'Z Threshold',          0.1],
  ['rsi_threshold',       'RSI Threshold',        1],
  ['exhaustion_lookback', 'Lookback (bars)',      1],
  ['sl_atr_multiplier',   'SL × ATR',             0.05],
  ['tp_atr_multiplier',   'TP × ATR',             0.1],
  ['max_holding_candles', 'Max Hold (bars)',      1],
  ['sma200z_threshold',   'SMA200 Z Threshold',   0.1],
  ['adx_max',             'ADX Max',              1],
  ['base_risk_pct',       'Base Risk %',          0.001],
];

const TOGGLES = [
  ['ml_gate_enabled', 'ML Gate'],
  ['lstm_enabled',    'LSTM Engine'],
];

export default function ConfigPanel() {
  const [cfg, setCfg] = useState(null);
  const [draft, setDraft] = useState({});
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);

  useEffect(() => {
    api.config().then((c) => { setCfg(c); setDraft({}); }).catch((e) => setErr(e.message));
  }, []);

  function set(field, value) {
    setDraft({ ...draft, [field]: value });
  }

  async function save() {
    setBusy(true);
    setErr(null);
    try {
      const res = await api.patchConfig(draft);
      setCfg(res.config);
      setDraft({});
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }

  function val(field) {
    return draft[field] ?? cfg?.[field] ?? '';
  }

  if (!cfg) return <div style={{ color: 'var(--fg-dim)', fontSize: 12 }}>Loading config…</div>;

  const dirty = Object.keys(draft).length > 0;

  return (
    <div>
      {NUMERIC_FIELDS.map(([field, label, step]) => (
        <div className="form-row" key={field}>
          <label>{label}</label>
          <input
            type="number"
            step={step}
            value={val(field)}
            onChange={(e) => set(field, e.target.valueAsNumber)}
          />
        </div>
      ))}
      {TOGGLES.map(([field, label]) => (
        <div className="form-row" key={field}>
          <label>{label}</label>
          <input
            type="checkbox"
            checked={!!val(field)}
            onChange={(e) => set(field, e.target.checked)}
          />
        </div>
      ))}

      {err && <div style={{ color: 'var(--red)', fontSize: 12, marginTop: 8 }}>Error: {err}</div>}
      <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
        <button className="primary" onClick={save} disabled={!dirty || busy}>
          {busy ? 'Saving…' : 'Apply Changes'}
        </button>
        <button onClick={() => setDraft({})} disabled={!dirty || busy}>Reset</button>
      </div>
    </div>
  );
}
