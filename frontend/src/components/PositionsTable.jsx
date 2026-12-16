import React from 'react';

export default function PositionsTable({ openPositions, openPositionsList }) {
  // Backend now ships both shapes; prefer the list form, fall back to dict.
  let entries;
  if (Array.isArray(openPositionsList) && openPositionsList.length > 0) {
    entries = openPositionsList.map((p) => [p.asset, p]);
  } else if (Array.isArray(openPositions)) {
    entries = openPositions.map((p) => [p.asset || p.symbol || '?', p]);
  } else {
    entries = Object.entries(openPositions || {});
  }
  if (entries.length === 0) {
    return <div style={{ color: 'var(--fg-dim)', fontSize: 12, padding: '8px 0' }}>No open positions.</div>;
  }
  return (
    <table>
      <thead>
        <tr>
          <th>Asset</th>
          <th>Side</th>
          <th>Entry</th>
          <th>Size</th>
          <th>Opened</th>
          <th>ML Prob</th>
        </tr>
      </thead>
      <tbody>
        {entries.map(([asset, p]) => (
          <tr key={asset}>
            <td>{asset}</td>
            <td style={{ color: p.action === 'BUY' ? 'var(--green)' : 'var(--red)', fontWeight: 600 }}>
              {p.action}
            </td>
            <td>{Number(p.entry_price).toFixed(4)}</td>
            <td>{Number(p.fill_size).toFixed(4)}</td>
            <td>{p.opened_at?.slice(11, 19) || '—'}</td>
            <td>{Number(p.ml_prob || 0).toFixed(2)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
