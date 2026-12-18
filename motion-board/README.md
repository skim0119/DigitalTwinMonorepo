# Motion Board

![Dashboard](https://img.shields.io/badge/Dashboard-7C3AED?style=flat-square) ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) ![Node.js](https://img.shields.io/badge/Node.js-475569?style=flat-square) ![Web UI](https://img.shields.io/badge/Web_UI-475569?style=flat-square)

**Views recordings from** [`experiment`](../experiment/README.md) · **Live simulation** [`digital-twin`](../digital-twin/README.md)

Motion Board is a local viewer for saved experiment recordings. Run experiments separately using the experiment scripts.

With the digital twin running, choose **Live twin** to use the experiment
debug-board controls. Open the Viser arm viewer separately using the link in
the live view. The speed indicator reports simulation time divided by elapsed
real time. The controls operate the simulated arm only.

```sh
npm ci
npm run build
npm start
```

Open [Motion Board on port 8082](http://127.0.0.1:8082). It scans the checkout's `output/` directory recursively for completed run bundles and combined Exp 1/Exp 2 bending CSVs. Copy recordings there, press **Refresh**, and choose one. To scan another directory, use `npm start -- --output-dir /path/to/recordings`; use `--port` to change the local port. You can also import an Exp 1 or Exp 2 bending CSV directly.

Select trials to overlay their 3D trajectories. Drag to orbit, scroll to zoom, and use **Fit view** to recenter. The timeline moves orientation markers and shows command and load traces for the selected tendon. Select completed repeats of the same sequence to display their mean and spread.

For the focused trial, select a rigid body and mark an interval to flag, exclude, or interpolate a gap of at most 250 ms. Alternatively, select samples in the 3D view and delete them; undo restores them. Use **Download reviewed CSV** to save the cleaned poses, or **Download mean CSV** for the displayed mean. Original files are never changed. Review annotations and trial inclusion choices remain in memory only and are lost on refresh or closing the page, so export the reviewed CSV before leaving.

Run `npm test` for review and averaging tests.
