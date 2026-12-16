import React from 'react';

function fmtMoney(v) {
  return `$${(Number(v) || 0).toFixed(2)}`;
}
function fmtPct(v, decimals = 2) {
  const n = Number(v) || 0;
  return `${n >= 0 ? '+' : ''}${n.toFixed(decimals)}%`;
}

export default function MetricsPanel({ state, metrics }) {
  const equity   = state?.equity ?? metrics?.current_equity ?? 1000;
  const maxEq    = state?.max_equity ?? metrics?.max_equity ?? 1000;
  const ddPct    = state?.drawdown_pct ?? metrics?.drawdown_pct ?? 0;
  const totalRet = metrics?.total_return_pct ?? 0;
  const winRate  = metrics?.win_rate ?? 0;
  const pf       = metrics?.profit_factor ?? 0;
  const cs       = state?.consecutive_sls ?? 0;
  const recovery = state?.recovery_mode ?? 'NORMAL';

  const retClass = totalRet >= 0 ? 'green' : 'red';
  const ddClass  = ddPct < 5 ? '' : ddPct < 10 ? '' : 'red';

  return (
    <div className="metrics-grid">
      <div className="metric">
        <div className="label">Equity</div>
        <div className="value">{fmtMoney(equity)}</div>
      </div>
      <div className="metric">
        <div className="label">Total Return</div>
        <div className={`value ${retClass}`}>{fmtPct(totalRet)}</div>
      </div>
      <div className="metric">
        <div className="label">Drawdown</div>
        <div className={`value ${ddClass}`}>{fmtPct(-ddPct, 2)}</div>
      </div>
      <div className="metric">
        <div className="label">Peak Equity</div>
        <div className="value">{fmtMoney(maxEq)}</div>
      </div>
      <div className="metric">
        <div className="label">Win Rate</div>
        <div className="value">{winRate.toFixed(1)}%</div>
      </div>
      <div className="metric">
        <div className="label">Profit Factor</div>
        <div className="value">{pf ? pf.toFixed(2) : '—'}</div>
      </div>
      <div className="metric">
        <div className="label">Consecutive SLs</div>
        <div className={`value ${cs >= 3 ? 'red' : ''}`}>{cs}</div>
      </div>
      <div className="metric">
        <div className="label">Recovery Mode</div>
        <div className={`value ${recovery !== 'NORMAL' ? 'red' : ''}`}>{recovery}</div>
      </div>
    </div>
  );
}
