import { useEffect, useState } from 'react';
import { LiveArm } from './live-arm';
import type { LiveLinks } from './live-arm';

type TwinState = {
  realtime_factor: number | null;
  sim_time_s: number;
  owner: string | null;
  fault: string | null;
  links: LiveLinks;
  ports: { viewer: number; debug_board: number } | null;
};

export function LiveTwin({ onRecordings }: { onRecordings: () => void }) {
  const [state, setState] = useState<TwinState | null>(null);
  useEffect(() => {
    let stopped = false;
    let timer = 0;
    async function update() {
      try {
        const response = await fetch('/twin/status', { cache: 'no-store' });
        if (!response.ok) throw new Error('Twin unavailable');
        const next = await response.json() as TwinState;
        if (!stopped) setState(next);
      } catch {
        if (!stopped) setState(null);
      }
      if (!stopped) timer = window.setTimeout(update, 100);
    }
    void update();
    return () => { stopped = true; window.clearTimeout(timer); };
  }, []);

  const url = (port: number) => {
    const next = new URL(window.location.href);
    next.port = String(port);
    next.pathname = '/'; next.search = ''; next.hash = '';
    return next.href;
  };
  return <>
    <header className="top"><h1>Motion Board</h1><div className="top-actions">
      <span className={state ? 'connection online' : 'connection offline'}>
        {state ? 'Digital twin connected' : 'Digital twin unavailable'}</span>
      <button onClick={onRecordings}>Recordings</button>
    </div></header>
    <div className="live-heading">
      <div><h2>Live digital twin</h2>
        <p>Use Continuous interaction to control the simulated arm.</p></div>
      <div className="live-speed" role="status">
        <span>Simulation speed</span>
        <strong>{state?.realtime_factor == null ? '—' : state.realtime_factor.toFixed(2) + '×'}</strong>
        <small>relative to real time</small>
      </div>
    </div>
    {!state && <p className="error">Start the twin with <code>make create-digital-twin</code>.</p>}
    {state?.fault && <p className="error">Simulation fault: {state.fault}</p>}
    {state?.ports && <div className="live-layout">
      <section><h3>Continuous control</h3>
        <iframe title="Twin continuous control" src={url(state.ports.debug_board) + '?embed=1'} /></section>
      <section><h3>Simulated arm <a className="detailed-view" href={url(state.ports.viewer)} target="_blank" rel="noreferrer">Detailed viewer</a></h3>
        <LiveArm links={state.links} /></section>
    </div>}
  </>;
}
