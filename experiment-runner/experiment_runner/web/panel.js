(() => {
  const api = '/api/experiment';
  const fileInput = document.querySelector('#csv');
  const check = document.querySelector('#check');
  const button = document.querySelector('#run');
  const message = document.querySelector('#message');
  const history = document.querySelector('#history');
  const uploadMode = document.querySelector('#upload-mode');
  const designMode = document.querySelector('#design-mode');
  let validFile = null, runnerState = 'unavailable', submitting = false, lastHistory;
  let validation = 0, validationTimer, source = 'upload';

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

  function createDesigner() {
    const duration = document.querySelector('#profile-duration');
    const maximum = document.querySelector('#profile-maximum');
    const plots = document.querySelector('#profile-plots');
    const label = document.querySelector('#point-label');
    const timeInput = document.querySelector('#point-time');
    const forceInput = document.querySelector('#point-force');
    const remove = document.querySelector('#remove-point');
    const colors = ['#226b50', '#2d6fa4', '#b25a2d', '#8258a0', '#b44359', '#227a80'];
    const curves = colors.map(color => ({color, enabled: false, points: [{x: 0, y: 0}, {x: 1, y: 0}]}));
    const svgNS = 'http://www.w3.org/2000/svg';
    const left = 38, right = 342, top = 12, bottom = 146;
    let selectedCurve = 0, selectedPoint = 0, dragging = null, pointError = '';

    function settings() {
      const seconds = Number(duration.value), max = Number(maximum.value);
      if (!duration.value || !Number.isFinite(seconds) || seconds < 0.1 || seconds > 600)
        throw Error('Duration must be between 0.1 and 600 seconds.');
      if (!maximum.value || !Number.isFinite(max) || max < 0.001)
        throw Error('Plot maximum must be at least 0.001 kgf.');
      const highest = Math.max(...curves.flatMap(curve => curve.points.map(point => point.y)));
      if (max < highest) throw Error(`Plot maximum must include the highest point (${highest.toFixed(3)} kgf).`);
      if (pointError) throw Error(pointError);
      return {seconds, max};
    }

    function valueAt(points, x) {
      const next = points.findIndex((point, index) => index > 0 && x <= point.x);
      if (next < 0) return points[points.length - 1].y;
      const a = points[next - 1], b = points[next];
      const t = Math.max(0, Math.min(1, (x - a.x) / (b.x - a.x)));
      return a.y + (b.y - a.y) * t * t * (3 - 2 * t);
    }

    function node(name, attributes, text) {
      const element = document.createElementNS(svgNS, name);
      for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
      if (text !== undefined) element.textContent = text;
      return element;
    }

    function render() {
      let seconds, max;
      try { ({seconds, max} = settings()); } catch (_) { return; }
      curves.forEach((curve, index) => {
        const {svg, card, checkbox} = curve;
        card.classList.toggle('selected', index === selectedCurve);
        checkbox.checked = curve.enabled;
        svg.setAttribute('aria-label', `Tendon ${index + 1} force graph, ${curve.enabled ? 'enabled' : 'idle'}. Focus to edit using the point controls.`);
        svg.replaceChildren();
        for (let i = 0; i <= 2; i++) {
          const y = top + i * (bottom - top) / 2;
          svg.append(node('line', {x1: left, y1: y, x2: right, y2: y, stroke: '#dce5e0'}));
          svg.append(node('text', {x: left - 5, y: y + 3, 'text-anchor': 'end'}, Number((max * (1 - i / 2)).toPrecision(3))));
        }
        for (let i = 0; i <= 2; i++) {
          const x = left + i * (right - left) / 2;
          svg.append(node('line', {x1: x, y1: top, x2: x, y2: bottom, stroke: '#dce5e0'}));
          svg.append(node('text', {x, y: bottom + 16, 'text-anchor': 'middle'}, `${Number((seconds * i / 2).toFixed(2))} s`));
        }
        const samples = new Set(Array.from({length: 101}, (_, i) => i / 100));
        curve.points.forEach(point => samples.add(point.x));
        const path = [...samples].sort((a, b) => a - b).map((x, i) =>
          `${i ? 'L' : 'M'} ${left + x * (right - left)} ${bottom - valueAt(curve.points, x) / max * (bottom - top)}`).join(' ');
        svg.append(node('path', {d: path, fill: 'none', stroke: curve.enabled ? curve.color : '#a8b6af',
                                 'stroke-width': 2.5, 'stroke-linecap': 'round'}));
        curve.points.forEach((point, pointIndex) => {
          const active = index === selectedCurve && pointIndex === selectedPoint;
          svg.append(node('circle', {cx: left + point.x * (right - left), cy: bottom - point.y / max * (bottom - top),
                                     r: active ? 5.5 : 4, fill: active ? curve.color : 'white',
                                     stroke: curve.enabled ? curve.color : '#a8b6af', 'stroke-width': 2}));
        });
      });
    }

    function showPoint() {
      const curve = curves[selectedCurve], point = curve.points[selectedPoint];
      const endpoint = selectedPoint === 0 || selectedPoint === curve.points.length - 1;
      label.textContent = `Tendon ${selectedCurve + 1} · ${selectedPoint === 0 ? 'start' : endpoint ? 'end' : 'point'}`;
      timeInput.value = Number((point.x * Number(duration.value)).toFixed(6));
      timeInput.disabled = endpoint;
      forceInput.value = Number(point.y.toFixed(4));
      remove.disabled = endpoint;
    }

    function changed() {
      render();
      scheduleValidation();
    }

    function position(event, svg) {
      const box = svg.getBoundingClientRect();
      return {x: (event.clientX - box.left) * 360 / box.width,
              y: (event.clientY - box.top) * 174 / box.height};
    }

    curves.forEach((curve, index) => {
      const card = document.createElement('div');
      card.className = 'profile-plot';
      const heading = document.createElement('label');
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      heading.append(checkbox, document.createTextNode(`Tendon ${index + 1}`));
      const svg = node('svg', {viewBox: '0 0 360 174', tabindex: 0, role: 'img'});
      card.append(heading, svg);
      plots.append(card);
      Object.assign(curve, {card, checkbox, svg});
      checkbox.addEventListener('change', () => {
        curve.enabled = checkbox.checked;
        selectedCurve = index;
        selectedPoint = 0;
        pointError = '';
        showPoint();
        changed();
      });
      svg.addEventListener('focus', () => {
        if (selectedCurve !== index) {
          const hadError = Boolean(pointError);
          selectedCurve = index;
          selectedPoint = 0;
          pointError = '';
          showPoint();
          render();
          if (hadError) scheduleValidation();
        }
      });
      svg.addEventListener('pointerdown', event => {
        let max;
        try { ({max} = settings()); } catch (_) { return; }
        const pos = position(event, svg);
        if (pos.x < left - 8 || pos.x > right + 8 || pos.y < top - 8 || pos.y > bottom + 8) return;
        const x = Math.max(0, Math.min(1, (pos.x - left) / (right - left)));
        const y = Math.max(0, Math.min(max, (bottom - pos.y) / (bottom - top) * max));
        let closest = -1, distance = 12;
        curve.points.forEach((point, pointIndex) => {
          const d = Math.hypot(pos.x - (left + point.x * (right - left)), pos.y - (bottom - point.y / max * (bottom - top)));
          if (d < distance) { closest = pointIndex; distance = d; }
        });
        if (closest < 0) {
          const newX = Math.max(0.0001, Math.min(0.9999, x));
          closest = curve.points.findIndex(point => point.x >= newX);
          const previous = curve.points[closest - 1], next = curve.points[closest];
          if (next.x - previous.x <= 0.0002) return;
          curve.points.splice(closest, 0, {x: Math.max(previous.x + 0.0001, Math.min(next.x - 0.0001, newX)), y});
        }
        curve.enabled = true;
        selectedCurve = index;
        selectedPoint = closest;
        pointError = '';
        dragging = event.pointerId;
        svg.setPointerCapture(event.pointerId);
        showPoint();
        changed();
        event.preventDefault();
      });
      svg.addEventListener('pointermove', event => {
        if (dragging !== event.pointerId || selectedCurve !== index) return;
        let max;
        try { ({max} = settings()); } catch (_) { return; }
        const pos = position(event, svg), points = curve.points, point = points[selectedPoint];
        if (selectedPoint > 0 && selectedPoint < points.length - 1) {
          point.x = Math.max(points[selectedPoint - 1].x + 0.0001,
                             Math.min(points[selectedPoint + 1].x - 0.0001, (pos.x - left) / (right - left)));
        }
        point.y = Math.max(0, Math.min(max, (bottom - pos.y) / (bottom - top) * max));
        showPoint();
        changed();
      });
      for (const type of ['pointerup', 'pointercancel']) svg.addEventListener(type, event => {
        if (dragging === event.pointerId) { dragging = null; scheduleValidation(0); }
      });
    });

    duration.addEventListener('input', () => { pointError = ''; showPoint(); changed(); });
    maximum.addEventListener('input', changed);
    timeInput.addEventListener('input', () => {
      const points = curves[selectedCurve].points, time = Number(timeInput.value), seconds = Number(duration.value);
      const x = time / seconds;
      pointError = !timeInput.value || !Number.isFinite(x) || x < points[selectedPoint - 1].x + 0.0001 ||
        x > points[selectedPoint + 1].x - 0.0001 ? 'Point time must be between its neighboring points.' : '';
      if (!pointError) points[selectedPoint].x = time / seconds;
      changed();
    });
    forceInput.addEventListener('input', () => {
      const force = Number(forceInput.value);
      pointError = !forceInput.value || !Number.isFinite(force) || force < 0 ? 'Point force must be nonnegative.' : '';
      if (!pointError) {
        curves[selectedCurve].points[selectedPoint].y = force;
        curves[selectedCurve].enabled = true;
        if (force > Number(maximum.value)) maximum.value = force;
      }
      changed();
    });
    document.querySelector('#add-point').addEventListener('click', () => {
      try { settings(); } catch (_) { return; }
      const curve = curves[selectedCurve], points = curve.points;
      const index = Math.min(selectedPoint, points.length - 2);
      if (points[index + 1].x - points[index].x <= 0.0002) return;
      const x = (points[index].x + points[index + 1].x) / 2;
      points.splice(index + 1, 0, {x, y: valueAt(points, x)});
      curve.enabled = true;
      selectedPoint = index + 1;
      pointError = '';
      showPoint();
      changed();
    });
    remove.addEventListener('click', () => {
      const points = curves[selectedCurve].points;
      if (selectedPoint === 0 || selectedPoint === points.length - 1) return;
      points.splice(selectedPoint, 1);
      selectedPoint--;
      pointError = '';
      showPoint();
      changed();
    });

    function file() {
      const {seconds} = settings();
      if (!curves.some(curve => curve.enabled)) throw Error('Click a plot or enable a tendon to design a profile.');
      const count = Math.ceil(seconds / 0.1);
      const times = new Set(Array.from({length: count + 1}, (_, i) => Number((seconds * i / count).toFixed(6))));
      curves.filter(curve => curve.enabled).forEach(curve =>
        curve.points.forEach(point => times.add(Number((point.x * seconds).toFixed(6)))));
      const rows = ['time_s,tendon_1,tendon_2,tendon_3,tendon_4,tendon_5,tendon_6'];
      [...times].sort((a, b) => a - b).forEach(time => {
        rows.push([time, ...curves.map(curve => curve.enabled ? valueAt(curve.points, time / seconds).toFixed(4) : '')].join(','));
      });
      return new File([rows.join('\n') + '\n'], 'custom-profile.csv', {type: 'text/csv'});
    }

    showPoint();
    render();
    return {file, render};
  }

  const designer = createDesigner();

  function scheduleValidation(delay = 200) {
    if (source !== 'design') return;
    clearTimeout(validationTimer);
    validation++;
    validFile = null;
    updateButton();
    check.className = '';
    check.textContent = 'Checking profile…';
    validationTimer = setTimeout(validate, delay);
  }

  async function validate() {
    clearTimeout(validationTimer);
    const request = ++validation;
    validFile = null;
    updateButton();
    check.className = '';
    let file;
    try {
      file = source === 'design' ? designer.file() : fileInput.files[0];
    } catch (error) {
      check.className = 'error';
      check.textContent = error.message;
      return;
    }
    if (!file) {
      check.textContent = 'Choose a CSV file to check it.';
      return;
    }
    if (!file.size || file.size > 8 * 1024 * 1024) {
      check.className = 'error';
      check.textContent = 'Choose a nonempty CSV no larger than 8 MiB.';
      return;
    }
    check.textContent = source === 'design' ? 'Checking profile…' : 'Checking CSV…';
    try {
      const response = await fetch(`${api}/validate`, {
        method: 'POST', headers: {'X-Spirob-Experiment': '1', 'Content-Type': 'text/csv'}, body: file,
      });
      if (!response.ok) throw Error(await errorFrom(response));
      const result = await response.json();
      if (request !== validation) return;
      validFile = file;
      check.className = 'success';
      check.textContent = `${source === 'design' ? 'Profile' : 'CSV'} looks valid · ${result.rows} rows · ${result.duration_s} s · kgf`;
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
      if (wasUnavailable && runnerState !== 'unavailable' && !validFile) validate();
    } catch (_) {
      runnerState = 'unavailable';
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
        const details = document.createElement('p');
        const timestamp = run.started || run.created;
        const date = new Date(timestamp);
        const when = Number.isNaN(date.valueOf()) ? timestamp : date.toLocaleString();
        const recorded = `${run.started ? 'Recorded' : 'Submitted'} ${when}`;
        title.textContent = run.filename || recorded;
        const duration = run.recorded_duration_s == null
          ? (run.duration == null ? '' : `${run.duration} s planned`)
          : `${run.recorded_duration_s.toFixed(2)} s recorded`;
        details.textContent = [
          run.filename ? recorded : '', run.status, duration,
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

  function selectSource(next) {
    source = next;
    uploadMode.setAttribute('aria-selected', String(source === 'upload'));
    designMode.setAttribute('aria-selected', String(source === 'design'));
    uploadMode.tabIndex = source === 'upload' ? 0 : -1;
    designMode.tabIndex = source === 'design' ? 0 : -1;
    document.querySelector('#upload-source').hidden = source !== 'upload';
    document.querySelector('#design-source').hidden = source !== 'design';
    message.textContent = '';
    if (source === 'design') designer.render();
    validate();
  }

  uploadMode.addEventListener('click', () => selectSource('upload'));
  designMode.addEventListener('click', () => selectSource('design'));
  for (const tab of [uploadMode, designMode]) tab.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    const next = event.key === 'Home' ? 'upload' : event.key === 'End' ? 'design'
      : tab === uploadMode ? 'design' : 'upload';
    event.preventDefault();
    selectSource(next);
    (next === 'upload' ? uploadMode : designMode).focus();
  });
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
