import React from 'react';

export default function TradesLog({ trades }) {
  if (!trades || trades.length === 0) {
    return <div style={{ color: 'var(--fg-dim)', fontSize: 12, padding: '8px 0' }}>No trades yet.</div>;
  }

  return (
    <div className="trades">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>PnL</th>
            <th>ML Prob</th>
          </tr>
        </thead>
        <tbody>
          {trades.slice().reverse().map((t, i) => {
            const pnl = Number(t.pnl) || 0;
            return (
              <tr key={i}>
                <td>{trades.length - i}</td>
                <td style={{ color: pnl >= 0 ? 'var(--green)' : 'var(--red)', fontWeight: 600 }}>
                  {pnl >= 0 ? '+' : ''}{pnl.toFixed(2)}
                </td>
                <td>{Number(t.ml_prob || 0).toFixed(2)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
