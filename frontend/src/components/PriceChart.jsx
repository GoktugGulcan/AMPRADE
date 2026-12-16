import React, { useEffect, useRef, useState } from 'react';
import { createChart } from 'lightweight-charts';
import { api } from '../api/client.js';

const TF_OPTIONS = ['5m', '15m', '1h', '4h'];

export default function PriceChart({ asset }) {
  const wrapRef = useRef(null);
  const chartRef = useRef(null);
  const seriesRef = useRef(null);
  const [tf, setTf] = useState('15m');
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState(null);

  // create chart once
  useEffect(() => {
    if (!wrapRef.current) return;
    const chart = createChart(wrapRef.current, {
      layout: { background: { color: '#141821' }, textColor: '#8a94a7' },
      grid: { vertLines: { color: '#1c2230' }, horzLines: { color: '#1c2230' } },
      timeScale: { timeVisible: true, secondsVisible: false, borderColor: '#232a3a' },
      rightPriceScale: { borderColor: '#232a3a' },
      crosshair: { mode: 1 },
      autoSize: true,
    });
    const series = chart.addCandlestickSeries({
      upColor: '#2ecc71', downColor: '#ff5c5c',
      borderUpColor: '#2ecc71', borderDownColor: '#ff5c5c',
      wickUpColor: '#2ecc71', wickDownColor: '#ff5c5c',
    });
    chartRef.current = chart;
    seriesRef.current = series;
    return () => chart.remove();
  }, []);

  // (re)load candles when asset/tf change
  useEffect(() => {
    if (!asset) return;
    let cancelled = false;
    setLoading(true);
    setErr(null);
    api.candles(asset, tf, 300)
      .then((res) => {
        if (cancelled) return;
        const data = (res.candles || []).map((c) => ({
          time: Math.floor(new Date(c.timestamp).getTime() / 1000),
          open: c.open, high: c.high, low: c.low, close: c.close,
        }));
        seriesRef.current?.setData(data);
        chartRef.current?.timeScale().fitContent();
        setLoading(false);
      })
      .catch((e) => { if (!cancelled) { setErr(e.message); setLoading(false); } });
    return () => { cancelled = true; };
  }, [asset, tf]);

  return (
    <div>
      <h2>
        <span>{asset || '—'} · Price</span>
        <span>
          {TF_OPTIONS.map((opt) => (
            <button
              key={opt}
              className={tf === opt ? 'primary' : ''}
              onClick={() => setTf(opt)}
              style={{ marginLeft: 4, padding: '3px 8px' }}
            >{opt}</button>
          ))}
        </span>
      </h2>
      {err && <div style={{ color: 'var(--red)', fontSize: 12 }}>Error: {err}</div>}
      {loading && <div style={{ color: 'var(--fg-dim)', fontSize: 12 }}>Loading…</div>}
      <div ref={wrapRef} className="chart-wrap" />
    </div>
  );
}
