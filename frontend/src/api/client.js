// Thin REST + WebSocket client targeting the AMPRADE FastAPI backend.
// Vite proxies /api -> backend during dev so all calls are same-origin.

const BASE = '/api';

async function _json(res) {
  if (!res.ok) {
    let detail = await res.text().catch(() => res.statusText);
    try { detail = JSON.parse(detail).detail ?? detail; } catch (_) {}
    throw new Error(`${res.status} ${detail}`);
  }
  return res.json();
}

export const api = {
  // Reads
  health:           () => fetch(`${BASE}/health`).then(_json),
  config:           () => fetch(`${BASE}/config`).then(_json),
  state:            () => fetch(`${BASE}/state`).then(_json),
  metrics:          () => fetch(`${BASE}/metrics`).then(_json),
  supportedAssets:  () => fetch(`${BASE}/assets/supported`).then(_json),
  candles:  (asset, tf = '15m', limit = 200) =>
    fetch(`${BASE}/candles/${encodeURIComponent(asset)}?tf=${tf}&limit=${limit}`).then(_json),

  // Mutations
  patchConfig: (patch) => fetch(`${BASE}/config`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  }).then(_json),

  setActive: (assets) => fetch(`${BASE}/assets/active`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ assets }),
  }).then(_json),

  startAgent: () => fetch(`${BASE}/agent/start`, { method: 'POST' }).then(_json),
  stopAgent:  () => fetch(`${BASE}/agent/stop`,  { method: 'POST' }).then(_json),
  equityCurve: () => fetch(`${BASE}/equity-curve`).then(_json),
  exportTradesCsv: () => `${BASE}/trades.csv`,

  // Settings + secrets vault
  settings: () => fetch(`${BASE}/settings`).then(_json),
  saveSecrets: (secrets) => fetch(`${BASE}/settings/secrets`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(secrets),
  }).then(_json),
  deleteSecret: (key) => fetch(`${BASE}/settings/secrets/${encodeURIComponent(key)}`, {
    method: 'DELETE',
  }).then(_json),
  patchRisk: (patch) => fetch(`${BASE}/settings/risk`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  }).then(_json),
  testService: (service) => fetch(`${BASE}/settings/test/${service}`, {
    method: 'POST',
  }).then(_json),
  completeOnboarding: () => fetch(`${BASE}/settings/onboarding/complete`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ accepted_risk: true }),
  }).then(_json),
};

/**
 * openStateSocket
 * ---------------
 * Opens a WebSocket to the backend with exponential-backoff auto-reconnect.
 *  - capped at 30s per attempt
 *  - aborts when caller invokes the returned controller's close()
 *  - delivers `{ type: 'open' | 'message' | 'close' }` style events to onEvent
 *
 * The previous implementation reconnected every 2s indefinitely, which
 * hammered the backend during outages. Backoff is doubled each failure
 * (2s → 4s → 8s → 16s → 30s cap) and reset to 2s on a successful open.
 */
export function openStateSocket(onMessage, onClose) {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${proto}//${window.location.host}/ws`;

  let stopped = false;
  let ws = null;
  let backoffMs = 2000;
  const MAX_BACKOFF_MS = 30000;
  let timer = null;

  function connect() {
    if (stopped) return;
    try {
      ws = new WebSocket(url);
    } catch (_) {
      scheduleReconnect();
      return;
    }
    ws.onopen = () => { backoffMs = 2000; };
    ws.onmessage = (e) => {
      try { onMessage(JSON.parse(e.data)); } catch (_) {}
    };
    ws.onerror = () => { /* surfaced via onclose */ };
    ws.onclose = () => {
      try { onClose && onClose(); } catch (_) {}
      scheduleReconnect();
    };
  }

  function scheduleReconnect() {
    if (stopped) return;
    if (timer) clearTimeout(timer);
    timer = setTimeout(connect, backoffMs);
    backoffMs = Math.min(backoffMs * 2, MAX_BACKOFF_MS);
  }

  connect();

  return {
    close() {
      stopped = true;
      if (timer) clearTimeout(timer);
      try { ws && ws.close(); } catch (_) {}
    },
  };
}
