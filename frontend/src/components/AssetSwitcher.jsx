import React, { useEffect, useState } from 'react';
import { api } from '../api/client.js';

export default function AssetSwitcher({ selected, onSelect, onActiveChange }) {
  const [data, setData] = useState({ supported: [], validated: [], active: [] });
  const [busy, setBusy] = useState(null);

  useEffect(() => {
    api.supportedAssets().then(setData).catch(console.error);
  }, []);

  async function activate(asset) {
    if (!data.validated.includes(asset)) {
      alert(
        `${asset} has no validated params yet.\n\n` +
        `Run "python sweep_walkforward.py --asset ${asset}" first, ` +
        `then update config.PER_ASSET_PARAMS.`
      );
      return;
    }
    setBusy(asset);
    try {
      const res = await api.setActive([asset]);
      onActiveChange?.(res.active);
      const fresh = await api.supportedAssets();
      setData(fresh);
      onSelect?.(asset);
    } catch (e) {
      alert(`Activation failed: ${e.message}`);
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="asset-switcher">
      {data.supported.map((sym) => {
        const isActive = data.active.includes(sym);
        const isValidated = data.validated.includes(sym);
        const isSelected = selected === sym;
        return (
          <div
            key={sym}
            className={`asset-row ${isSelected ? 'active' : ''}`}
            onClick={() => onSelect?.(sym)}
            title={isValidated ? 'Validated' : 'Needs walk-forward sweep'}
          >
            <span className="symbol">{sym}</span>
            <span className={`badge ${isValidated ? 'validated' : ''}`}>
              {isValidated ? 'VALIDATED' : 'UNVALIDATED'}
            </span>
            <button
              className={isActive ? 'primary' : ''}
              disabled={busy === sym || !isValidated}
              onClick={(e) => { e.stopPropagation(); activate(sym); }}
              title={isActive ? 'Agent is watching this asset for signals'
                              : isValidated ? 'Activate this asset' : 'Run sweep first'}
            >
              {isActive ? '● WATCHING' : isValidated ? 'Activate' : 'Locked'}
            </button>
          </div>
        );
      })}
    </div>
  );
}
