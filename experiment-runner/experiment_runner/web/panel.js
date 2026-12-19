(() => {
  const api = '/api/experiment';
  const fileInput = document.querySelector('#csv');
  const check = document.querySelector('#check');
  const button = document.querySelector('#run');
  const status = document.querySelector('#runner-status');
  const message = document.querySelector('#message');
  const history = document.querySelector('#history');
  let validFile = null, runnerState = 'unavailable', submitting = false, lastHistory;
  let validation = 0;

  function updateButton() {
    button.disabled = !validFile || runnerState !== 'ready' || submitting;
  }

  async function errorFrom(response) {
    try {
      const body = await response.json();
      return body.error || `Request failed (${response.status}).`;
    } catch (_) {
      return `Request failed (${response.status}).`;
    }
  }

  function fileSize(bytes) {
    const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let unit = 0;
    while (bytes >= 1024 && unit < units.length - 1) {
      bytes /= 1024;
      unit++;
    }
    return `${unit ? bytes.toFixed(1) : bytes} ${units[unit]}`;
  }

  async function validate() {
    const file = fileInput.files[0], request = ++validation;
    validFile = null;
    updateButton();
    check.className = '';
    if (!file) {
      check.textContent = 'Choose a CSV file to check it.';
      return;
    }
    if (!file.size || file.size > 8 * 1024 * 1024) {
      check.className = 'error';
      check.textContent = 'Choose a nonempty CSV no larger than 8 MiB.';
      return;
    }
    check.textContent = 'Checking CSV…';
    try {
      const response = await fetch(`${api}/validate`, {
        method: 'POST', headers: {'X-Spirob-Experiment': '1', 'Content-Type': 'text/csv'}, body: file,
      });
      if (!response.ok) throw Error(await errorFrom(response));
      const result = await response.json();
      if (request !== validation) return;
      validFile = file;
      check.className = 'success';
      check.textContent = `CSV looks valid · ${result.rows} rows · ${result.duration_s} s · kgf`;
    } catch (error) {
      if (request !== validation) return;
      check.className = 'error';
      check.textContent = error.message || 'Could not check the CSV.';
    }
    updateButton();
  }

  async function updateStatus() {
    try {
      const response = await fetch(`${api}/status`, {cache: 'no-store'});
      if (!response.ok) throw Error(await errorFrom(response));
      const data = await response.json();
      const wasUnavailable = runnerState === 'unavailable';
      runnerState = data.state;
      if (wasUnavailable && runnerState !== 'unavailable' && fileInput.files[0] && !validFile) validate();
      const state = {ready: 'Ready', running: 'Experiment running',
        paused: 'Motors are in use by another tool', unavailable: 'Unavailable'}[runnerState] || 'Unavailable';
      status.textContent = `Experiment runner · ${state}`;
      status.className = runnerState === 'unavailable' ? 'error' : '';
    } catch (_) {
      runnerState = 'unavailable';
      status.textContent = 'Experiment runner unavailable. Check that its service is running.';
      status.className = 'error';
    }
    updateButton();
  }

  async function updateHistory() {
    try {
      const response = await fetch(`${api}/runs`, {cache: 'no-store'});
      if (!response.ok) throw Error(await errorFrom(response));
      const data = await response.json();
      const updated = JSON.stringify(data.runs);
      if (updated === lastHistory) return;
      lastHistory = updated;
      const entries = data.runs.map(run => {
        const row = document.createElement('div');
        row.className = 'run';
        const description = document.createElement('div');
        const title = document.createElement('strong');
        title.textContent = run.filename || 'CSV upload';
        const details = document.createElement('p');
        const timestamp = run.started || run.created;
        const date = new Date(timestamp);
        const when = Number.isNaN(date.valueOf()) ? timestamp : date.toLocaleString();
        const duration = run.recorded_duration_s == null
          ? (run.duration == null ? '' : `${run.duration} s planned`)
          : `${run.recorded_duration_s.toFixed(2)} s recorded`;
        details.textContent = [
          `${run.started ? 'Recorded' : 'Submitted'} ${when}`, run.status, duration,
          run.result_size_bytes == null ? '' : fileSize(run.result_size_bytes),
          run.all_points_clouds ? 'marker positions' : '',
        ].filter(Boolean).join(' · ');
        description.append(title, details);
        if (run.error) {
          const error = document.createElement('p');
          error.className = 'error';
          error.textContent = run.error;
          description.append(error);
        }
        row.append(description);
        if (run.result_available) {
          const download = document.createElement('a');
          download.className = 'download';
          download.href = `${api}/runs/${encodeURIComponent(run.id)}/result.csv`;
          download.textContent = 'Download CSV';
          download.setAttribute('download', '');
          row.append(download);
        }
        return row;
      });
      history.replaceChildren(...entries);
      if (!entries.length) history.textContent = 'No experiments yet.';
    } catch (_) {
      if (lastHistory !== null) history.textContent = 'Could not load experiment history.';
      lastHistory = null;
    }
  }

  fileInput.addEventListener('change', validate);
  button.addEventListener('click', async () => {
    const file = validFile;
    if (!file || runnerState !== 'ready' || submitting) return;
    submitting = true;
    updateButton();
    message.className = '';
    message.textContent = 'Submitting experiment…';
    const clouds = document.querySelector('#clouds').checked ? '?all-points-clouds=1' : '';
    try {
      const response = await fetch(`${api}/run${clouds}`, {
        method: 'POST', headers: {'X-Spirob-Experiment': '1', 'Content-Type': 'text/csv',
          'X-Experiment-Filename': encodeURIComponent(file.name)}, body: file,
      });
      if (!response.ok) throw Error(await errorFrom(response));
      await response.json();
      message.className = 'success';
      message.textContent = 'Experiment complete. Download its result below.';
    } catch (error) {
      message.className = 'error';
      message.textContent = error.message || 'Could not submit experiment. Check recent experiments.';
    } finally {
      submitting = false;
      updateButton();
      updateStatus();
      updateHistory();
    }
  });

  async function poll() {
    await Promise.all([updateStatus(), updateHistory()]);
    setTimeout(poll, 2000);
  }
  poll();
})();
