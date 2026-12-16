import React, { useEffect, useState } from 'react';
import { api } from '../api/client.js';

// Each row: [vaultKey, label, type, helpText]
const SECRET_FIELDS = [
  ['binance_api_key',       'Binance API Key',       'password',
    'Required only for LIVE trading. Read-only key is safest.'],
  ['binance_api_secret',    'Binance API Secret',    'password', null],
  ['cryptopanic_api_key',   'CryptoPanic API Key',   'password',
    'Optional. Boosts news coverage; free RSS feeds work without it.'],
  ['news_api_key',          'NewsAPI Key',           'password',
    'Optional fallback news source (newsapi.org).'],
  ['telegram_bot_token',    'Telegram Bot Token',    'password',
    'Optional. Get one from @BotFather on Telegram.'],
  ['telegram_chat_id',      'Telegram Chat ID',      'text',
    'The chat (or your user id) the bot should post alerts to.'],
];

// Which "Test" buttons map to which vault keys
const TEST_GROUPS = [
  { service: 'binance',     label: 'Test Binance',     keys: ['binance_api_key', 'binance_api_secret'] },
  { service: 'cryptopanic', label: 'Test CryptoPanic', keys: ['cryptopanic_api_key'] },
  { service: 'newsapi',     label: 'Test NewsAPI',     keys: ['news_api_key'] },
  { service: 'telegram',    label: 'Test Telegram',    keys: ['telegram_bot_token', 'telegram_chat_id'] },
];

const RISK_FIELDS = [
  ['base_risk_pct',            'Base Risk per Trade (%)', 0.001, 0.1,  0.001, (x) => (x * 100).toFixed(2)],
  ['max_concurrent_positions', 'Max Concurrent Positions', 1,    10,   1,    (x) => x],
  ['kill_switch_dd_pct',       'Kill-Switch Drawdown (%)', 0.05, 0.5,  0.01, (x) => (x * 100).toFixed(0)],
  ['max_daily_loss_pct',       'Max Daily Loss (%)',       0.005, 0.2, 0.005, (x) => (x * 100).toFixed(2)],
];

export default function SettingsPanel() {
  const [view, setView] = useState(null);
  const [secretDraft, setSecretDraft] = useState({});
  const [riskDraft, setRiskDraft] = useState({});
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState(null);
  const [err, setErr] = useState(null);
  const [testing, setTesting] = useState({});
  const [testResults, setTestResults] = useState({});

  function load() {
    api.settings()
      .then((v) => { setView(v); setSecretDraft({}); setRiskDraft({}); })
      .catch((e) => setErr(e.message));
  }

  useEffect(() => { load(); }, []);

  async function saveSecrets() {
    setBusy(true); setErr(null); setMsg(null);
    try {
      const res = await api.saveSecrets(secretDraft);
      setMsg(res.changed.length
        ? `Saved: ${res.changed.join(', ')}`
        : 'Nothing changed.');
      load();
    } catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  }

  async function clearSecret(key) {
    if (!window.confirm(`Remove stored value for ${key}?`)) return;
    setBusy(true); setErr(null); setMsg(null);
    try {
      await api.deleteSecret(key);
      setMsg(`Cleared ${key}`);
      load();
    } catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  }

  async function saveRisk() {
    setBusy(true); setErr(null); setMsg(null);
    try {
      const res = await api.patchRisk(riskDraft);
      setMsg(`Risk updated: ${Object.keys(res.changed).join(', ') || 'no changes'}`);
      load();
    } catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  }

  async function runTest(service) {
    setTesting({ ...testing, [service]: true });
    setTestResults({ ...testResults, [service]: null });
    try {
      const res = await api.testService(service);
      setTestResults((prev) => ({ ...prev, [service]: res }));
    } catch (e) {
      setTestResults((prev) => ({ ...prev, [service]: { ok: false, reason: e.message } }));
    } finally {
      setTesting((prev) => ({ ...prev, [service]: false }));
    }
  }

  if (!view) return <div className="muted">Loading settings…</div>;

  return (
    <div className="settings-panel">
      {err && <div className="error-banner">{err}</div>}
      {msg && <div className="info-banner">{msg}</div>}

      <h3>Connections</h3>
      <p className="muted small">
        Keys are encrypted at rest in <code>data/secrets.enc</code>.
        Empty fields keep the existing value; use <em>Clear</em> to wipe one.
      </p>

      <table className="settings-table">
        <tbody>
          {SECRET_FIELDS.map(([key, label, type, help]) => {
            const isSet = view.secrets_set[key];
            return (
              <tr key={key}>
                <td className="label">
                  <div>{label}</div>
                  {help && <div className="muted small">{help}</div>}
                </td>
                <td>
                  <input
                    type={type}
                    placeholder={isSet ? '•••••• (set — leave blank to keep)' : 'not set'}
                    value={secretDraft[key] || ''}
                    onChange={(e) =>
                      setSecretDraft({ ...secretDraft, [key]: e.target.value })
                    }
                    disabled={busy}
                  />
                </td>
                <td className="status-cell">
                  <span className={`pill ${isSet ? 'ok' : 'dim'}`}>
                    {isSet ? 'set' : '—'}
                  </span>
                  {isSet && (
                    <button className="link" onClick={() => clearSecret(key)} disabled={busy}>
                      clear
                    </button>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <div className="row gap">
        <button onClick={saveSecrets} disabled={busy || Object.keys(secretDraft).length === 0}>
          Save secrets
        </button>
      </div>

      <h3 style={{ marginTop: '1.5rem' }}>Connection Tests</h3>
      <div className="row gap wrap">
        {TEST_GROUPS.map(({ service, label }) => {
          const result = testResults[service];
          return (
            <div key={service} className="test-block">
              <button onClick={() => runTest(service)} disabled={!!testing[service]}>
                {testing[service] ? 'Testing…' : label}
              </button>
              {result && (
                <div className={`test-result ${result.ok ? 'ok' : 'fail'}`}>
                  {result.ok
                    ? (result.skipped ? '⊘ skipped — ' + (result.reason || 'not configured') : '✓ ok')
                    : `✗ ${result.reason || 'failed'}`}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <h3 style={{ marginTop: '1.5rem' }}>Risk &amp; Mode</h3>
      <div className="row gap wrap">
        <div className={`pill ${view.paper_trading ? 'ok' : 'warn'}`}>
          {view.paper_trading ? 'PAPER TRADING' : 'LIVE TRADING'}
        </div>
        {!view.paper_trading && !view.live_ack && (
          <div className="pill warn">
            ⚠ I_CONFIRM_I_UNDERSTAND_RISK not set — live mode disabled
          </div>
        )}
      </div>

      <table className="settings-table">
        <tbody>
          {RISK_FIELDS.map(([field, label, min, max, step, fmt]) => {
            const current = riskDraft[field] !== undefined
              ? riskDraft[field]
              : view.risk[field];
            return (
              <tr key={field}>
                <td className="label">{label}</td>
                <td>
                  <input
                    type="number"
                    min={min}
                    max={max}
                    step={step}
                    value={current}
                    onChange={(e) =>
                      setRiskDraft({ ...riskDraft, [field]: parseFloat(e.target.value) })
                    }
                    disabled={busy}
                  />
                </td>
                <td className="muted small">
                  current: {fmt(view.risk[field])}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <div className="row gap">
        <button onClick={saveRisk} disabled={busy || Object.keys(riskDraft).length === 0}>
          Save risk settings
        </button>
      </div>
    </div>
  );
}
