import React, { useEffect, useRef, useState } from 'react';
import { api, openStateSocket } from './api/client.js';
import StatusPill from './components/StatusPill.jsx';
import AssetSwitcher from './components/AssetSwitcher.jsx';
import PriceChart from './components/PriceChart.jsx';
import MetricsPanel from './components/MetricsPanel.jsx';
import PositionsTable from './components/PositionsTable.jsx';
import TradesLog from './components/TradesLog.jsx';
import ConfigPanel from './components/ConfigPanel.jsx';
import AgentControls from './components/AgentControls.jsx';
import LiveScanPanel from './components/LiveScanPanel.jsx';
import SettingsPanel from './components/SettingsPanel.jsx';
import OnboardingWizard from './components/OnboardingWizard.jsx';

export default function App() {
  const [state, setState] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [selected, setSelected] = useState('SOL/USDT');
  const [wsConnected, setWsConnected] = useState(false);
  const [tab, setTab] = useState('dashboard');
  const [showOnboarding, setShowOnboarding] = useState(false);
  const wsRef = useRef(null);

  // initial fetches
  useEffect(() => {
    api.state().then(setState).catch(console.error);
    api.metrics().then(setMetrics).catch(console.error);
    api.supportedAssets().then((d) => {
      if (d.active && d.active.length > 0) setSelected(d.active[0]);
    }).catch(console.error);
    api.settings().then((s) => {
      if (!s.onboarded) setShowOnboarding(true);
    }).catch(() => {});
  }, []);

  // periodic metrics refresh (state arrives over ws, metrics is HTTP only)
  useEffect(() => {
    const id = setInterval(() => {
      api.metrics().then(setMetrics).catch(() => {});
    }, 5000);
    return () => clearInterval(id);
  }, []);

  // websocket — exponential backoff is handled inside openStateSocket
  useEffect(() => {
    const ctrl = openStateSocket(
      (msg) => {
        if (msg.type === 'state') setState(msg.data);
        setWsConnected(true);
      },
      () => setWsConnected(false),
    );
    wsRef.current = ctrl;
    return () => ctrl.close();
  }, []);

  function refreshState() {
    api.state().then(setState).catch(console.error);
  }

  return (
    <div className="app">
      {showOnboarding && (
        <OnboardingWizard onDone={() => setShowOnboarding(false)} />
      )}
      <header className="topbar">
        <h1><span className="accent">AMPRADE</span> · Crypto Prediction Engine</h1>
        <span className="spacer" />
        <span className="pill" title="WebSocket">
          <span className="dot" style={{ background: wsConnected ? 'var(--green)' : 'var(--fg-dim)' }} />
          {wsConnected ? 'live' : 'reconnecting'}
        </span>
        <StatusPill state={state} />
      </header>

      <aside className="sidebar">
        <div className="group">
          <div className="group-title">Agent</div>
          <AgentControls running={!!state?.agent_running} onChange={refreshState} />
        </div>
        <div className="group">
          <div className="group-title">Assets</div>
          <AssetSwitcher
            selected={selected}
            onSelect={setSelected}
            onActiveChange={refreshState}
          />
        </div>
      </aside>

      <main className="main">
        <section className="panel" style={{ gridColumn: '1 / -1' }}>
          <div className="tabs">
            <button
              className={tab === 'dashboard' ? 'active' : ''}
              onClick={() => setTab('dashboard')}
            >Dashboard</button>
            <button
              className={tab === 'settings' ? 'active' : ''}
              onClick={() => setTab('settings')}
            >Settings</button>
          </div>
        </section>

        {tab === 'dashboard' && (
          <>
            <section className="panel" style={{ gridColumn: '1 / -1' }}>
              <PriceChart asset={selected} />
            </section>

            <section className="panel">
              <h2>Performance</h2>
              <MetricsPanel state={state} metrics={metrics} />
            </section>

            <section className="panel">
              <h2>Live Signal Scan</h2>
              <LiveScanPanel state={state} />
            </section>

            <section className="panel">
              <h2>Open Positions</h2>
              <PositionsTable
                openPositions={state?.open_positions || {}}
                openPositionsList={state?.open_positions_list || []}
              />
            </section>

            <section className="panel">
              <h2>Strategy Config</h2>
              <ConfigPanel />
            </section>

            <section className="panel">
              <h2>Recent Trades</h2>
              <TradesLog trades={metrics?.recent_trades || []} />
            </section>
          </>
        )}

        {tab === 'settings' && (
          <section className="panel" style={{ gridColumn: '1 / -1' }}>
            <h2>Settings &amp; Connections</h2>
            <SettingsPanel />
          </section>
        )}
      </main>
    </div>
  );
}
