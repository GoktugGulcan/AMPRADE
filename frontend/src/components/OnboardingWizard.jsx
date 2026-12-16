import React, { useState } from 'react';
import { api } from '../api/client.js';

const STEPS = ['Welcome', 'Risk', 'Connections', 'Strategy'];

export default function OnboardingWizard({ onDone }) {
  const [step, setStep] = useState(0);
  const [accepted, setAccepted] = useState(false);
  const [secrets, setSecrets] = useState({});
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);

  function next() { setStep(Math.min(step + 1, STEPS.length - 1)); }
  function back() { setStep(Math.max(step - 1, 0)); }

  async function finish() {
    setBusy(true); setErr(null);
    try {
      const filled = Object.fromEntries(
        Object.entries(secrets).filter(([_, v]) => v && v.trim())
      );
      if (Object.keys(filled).length > 0) {
        await api.saveSecrets(filled);
      }
      await api.completeOnboarding();
      onDone && onDone();
    } catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  }

  return (
    <div className="modal-overlay">
      <div className="modal-card">
        <div className="modal-stepper">
          {STEPS.map((label, i) => (
            <span
              key={label}
              className={`step ${i === step ? 'active' : i < step ? 'done' : ''}`}
            >
              {i + 1}. {label}
            </span>
          ))}
        </div>

        {err && <div className="error-banner">{err}</div>}

        {step === 0 && (
          <div>
            <h2>Welcome to AMPRADE</h2>
            <p>This is a walk-forward validated crypto trading bot starter kit.</p>
            <ul className="muted">
              <li>Paper trading by default — no real funds at risk.</li>
              <li>Pre-validated strategies for SOL/USDT and BNB/USDT.</li>
              <li>Optional news + LSTM augmentation; works without paid APIs.</li>
              <li>Everything configurable from this dashboard. No env editing required.</li>
            </ul>
          </div>
        )}

        {step === 1 && (
          <div>
            <h2>Risk Acknowledgement</h2>
            <p>Before you continue, please read and confirm:</p>
            <ul className="muted">
              <li>Past backtest performance does <strong>not</strong> guarantee future results.</li>
              <li>Crypto markets are volatile; live trading can lose 100% of capital.</li>
              <li>This bot ships in <strong>paper trading mode</strong> — switching to live requires
                  setting <code>I_CONFIRM_I_UNDERSTAND_RISK=YES</code> in the environment.</li>
              <li>You are solely responsible for any trades the bot executes on your behalf.</li>
            </ul>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={accepted}
                onChange={(e) => setAccepted(e.target.checked)}
              />
              I understand and accept these risks.
            </label>
          </div>
        )}

        {step === 2 && (
          <div>
            <h2>Connections (Optional)</h2>
            <p className="muted small">
              All fields can be skipped now and added later under Settings.
              The bot works in paper mode with free RSS news only.
            </p>
            <table className="settings-table">
              <tbody>
                {[
                  ['cryptopanic_api_key', 'CryptoPanic API Key (optional, boosts news)'],
                  ['telegram_bot_token',  'Telegram Bot Token (optional, alerts)'],
                  ['telegram_chat_id',    'Telegram Chat ID'],
                  ['binance_api_key',     'Binance API Key (live trading only)'],
                  ['binance_api_secret',  'Binance API Secret'],
                ].map(([k, label]) => (
                  <tr key={k}>
                    <td className="label">{label}</td>
                    <td>
                      <input
                        type={k.includes('chat_id') ? 'text' : 'password'}
                        placeholder="leave blank to skip"
                        value={secrets[k] || ''}
                        onChange={(e) => setSecrets({ ...secrets, [k]: e.target.value })}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {step === 3 && (
          <div>
            <h2>Default Strategy</h2>
            <p>You're all set with the validated <strong>Two-Stage Exhaustion</strong> strategy on SOL/USDT.</p>
            <ul className="muted">
              <li>Trades rarely by design — typically a handful per week.</li>
              <li>You can switch active assets and tune thresholds anytime from the Strategy Config panel.</li>
              <li>Hit <strong>Start Agent</strong> on the dashboard once you finish.</li>
            </ul>
            <p className="muted small">Click <em>Finish</em> to save your settings and open the dashboard.</p>
          </div>
        )}

        <div className="modal-actions">
          <button onClick={back} disabled={step === 0 || busy}>Back</button>
          {step < STEPS.length - 1 ? (
            <button
              className="primary"
              onClick={next}
              disabled={(step === 1 && !accepted) || busy}
            >Next</button>
          ) : (
            <button className="primary" onClick={finish} disabled={busy}>
              {busy ? 'Saving…' : 'Finish'}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
