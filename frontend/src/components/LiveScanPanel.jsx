import React from 'react';

/**
 * LiveScanPanel — shows the agent's coarse system state, warmup progress,
 * data-readiness bars (LSTM/news), per-asset diagnostics, and signal cadence.
 *
 * The user's #1 concern when nothing is happening is "is it actually doing
 * anything?". This panel makes the answer visible without claiming the bot
 * is broken: by design, the strategy fires roughly once every 5 days on
 * SOL/USDT, and the news/LSTM pipeline needs weeks of data to mature.
 */
export default function LiveScanPanel({ state }) {
  const flags     = state?.flags || {};
  const lastScan  = flags.last_scan;
  const active    = state?.active_assets || [];
  const sysState  = state?.system_state || 'NOT_RUNNING';
  const warmup    = flags.warmup_progress || {};
  const lstmReady = flags.lstm_readiness;
  const sigStats  = flags.signal_stats;
  const newsCount = state?.news_article_count ?? 0;
  const newsNeed  = state?.lstm_min_articles ?? 200;
  const newsPct   = Math.min(1, newsCount / Math.max(newsNeed, 1));

  const STATE_META = {
    NOT_RUNNING:       { color: 'var(--fg-dim)', label: 'Agent stopped' },
    NO_DATA:           { color: 'var(--red, #d9534f)', label: 'No market data' },
    WARMING_UP:        { color: 'var(--yellow, #e0a93c)', label: 'Warming up market buffer' },
    WAITING_FOR_SIGNAL:{ color: 'var(--fg-dim)', label: 'Waiting for valid setup (by design)' },
    SIGNAL_TRIGGERED:  { color: 'var(--green, #4caf50)', label: 'Signal triggered' },
  };
  const meta = STATE_META[sysState] || STATE_META.NOT_RUNNING;

  const diagnostics = active
    .map((asset) => ({ asset, diag: flags[`diagnostic_${asset}`] }))
    .filter((d) => d.diag);

  function fmtTime(iso) {
    if (!iso) return '—';
    try {
      const d = new Date(iso);
      const sec = Math.max(0, Math.floor((Date.now() - d.getTime()) / 1000));
      if (sec < 60) return `${sec}s ago`;
      if (sec < 3600) return `${Math.floor(sec / 60)}m ${sec % 60}s ago`;
      if (sec < 86400) return `${Math.floor(sec / 3600)}h ago`;
      return `${Math.floor(sec / 86400)}d ago`;
    } catch (_) {
      return iso;
    }
  }

  function blockReason(d) {
    if (!d) return 'no scan yet';
    const z = d.z, rsi = d.rsi, ap = d.atr_pct, adx = d.adx;
    if (Math.abs(z) < 3.0)        return `Z ${z.toFixed(2)} (need |Z|>3.0)`;
    if (z < -3.0 && rsi >= 30)    return `panic Z but RSI ${rsi.toFixed(1)} >= 30`;
    if (z >  3.0 && rsi <= 70)    return `euphoria Z but RSI ${rsi.toFixed(1)} <= 70`;
    if (ap < 0.5)                 return `vol too low (atr_pct ${ap.toFixed(2)})`;
    if (adx > 45)                 return `trending hard (ADX ${adx.toFixed(1)})`;
    return 'reversal not confirmed at current bar';
  }

  function ProgressBar({ pct, color = 'var(--accent, #4cafef)' }) {
    return (
      <div style={{ height: 6, background: 'var(--panel-2, #222)', borderRadius: 3, overflow: 'hidden' }}>
        <div style={{ width: `${Math.round(pct * 100)}%`, height: '100%', background: color }} />
      </div>
    );
  }

  return (
    <div>
      {/* Top: coarse system state pill */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
        <span style={{
          padding: '2px 10px', borderRadius: 12,
          background: 'var(--panel-2, #222)', color: meta.color,
          fontSize: 12, fontWeight: 600,
        }}>
          {sysState.replace(/_/g, ' ')}
        </span>
        <span style={{ color: 'var(--fg-dim)', fontSize: 12 }}>{meta.label}</span>
        <span className="spacer" style={{ flex: 1 }} />
        <span style={{ fontSize: 11, color: 'var(--fg-dim)' }}>
          last scan {lastScan ? fmtTime(lastScan.ts) : 'waiting…'}
        </span>
      </div>

      {/* Per-asset warmup progress bars */}
      {Object.keys(warmup).length > 0 && (
        <div style={{ marginBottom: 12 }}>
          <div style={{ fontSize: 11, color: 'var(--fg-dim)', marginBottom: 4 }}>
            Market buffer warmup
          </div>
          {Object.entries(warmup).map(([asset, w]) => (
            <div key={asset} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
              <span style={{ width: 80, fontSize: 12 }}>{asset}</span>
              <div style={{ flex: 1 }}>
                <ProgressBar pct={w.progress} />
              </div>
              <span style={{ width: 90, fontSize: 11, color: 'var(--fg-dim)', textAlign: 'right' }}>
                {w.have}/{w.need}
              </span>
            </div>
          ))}
        </div>
      )}

      {/* News-data progress (LSTM) */}
      <div style={{ marginBottom: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--fg-dim)', marginBottom: 4 }}>
          <span>News data ({lstmReady?.status || 'IDLE'})</span>
          <span>{newsCount} / {newsNeed}</span>
        </div>
        <ProgressBar pct={newsPct} color="var(--purple, #b388ff)" />
        <div style={{ fontSize: 10, color: 'var(--fg-dim)', marginTop: 4 }}>
          LSTM/news engine activates when the news store reaches {newsNeed} articles.
          Until then the bot relies on the rule-based exhaustion strategy.
        </div>
      </div>

      {/* Diagnostics table */}
      {diagnostics.length === 0 ? (
        <div style={{ color: 'var(--fg-dim)', fontSize: 12 }}>
          No live diagnostics yet. The strategy needs 300 bars (~75 hours) of
          market history before it can scan.
        </div>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Asset</th><th>Price</th><th>Z</th><th>RSI</th><th>ADX</th><th>Status</th>
            </tr>
          </thead>
          <tbody>
            {diagnostics.map(({ asset, diag }) => {
              const isSignal = diag.action !== 'flat';
              return (
                <tr key={asset}>
                  <td>{asset}</td>
                  <td>{diag.price.toFixed(2)}</td>
                  <td style={{ color: Math.abs(diag.z) > 3 ? 'var(--yellow)' : 'inherit' }}>
                    {diag.z.toFixed(2)}
                  </td>
                  <td>{diag.rsi.toFixed(1)}</td>
                  <td>{diag.adx.toFixed(1)}</td>
                  <td style={{ color: isSignal ? 'var(--green)' : 'var(--fg-dim)' }}>
                    {isSignal ? `🎯 ${diag.action.toUpperCase()}` : blockReason(diag)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}

      {/* Signal frequency stats */}
      <div style={{ marginTop: 12, padding: '8px 10px', background: 'var(--panel-2)',
                    borderRadius: 4, fontSize: 11, color: 'var(--fg-dim)' }}>
        <div>
          <strong>Last signal:</strong>{' '}
          {sigStats?.last_signal
            ? `${sigStats.last_signal.action.toUpperCase()} ${sigStats.last_signal.asset} · ${fmtTime(sigStats.last_signal.ts)}`
            : 'none yet'}
        </div>
        <div>
          <strong>Cadence:</strong>{' '}
          {sigStats?.total_signals
            ? `${sigStats.total_signals} signals · avg ${sigStats.avg_gap_hours}h between`
            : 'collecting…'}
        </div>
        <div style={{ marginTop: 4 }}>
          💡 The bot scans {active.length || 1} validated asset
          {active.length === 1 ? '' : 's'} ({active.join(', ') || 'SOL/USDT'}) on
          15-minute candles. Exhaustion setups (|Z|&gt;3 + extreme RSI) are rare by
          design — typically a few per week across all active assets. The
          LSTM/news engine adds extra long/short signals once {newsNeed}+
          articles are stored.
        </div>
      </div>
    </div>
  );
}
