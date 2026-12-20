const assert = require('node:assert/strict');
const {File} = require('node:buffer');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

test('profiles submit checked CSV and results open in a separate preview', async () => {
  class Element {
    constructor() {
      this.children = [];
      this.listeners = {};
      this.attributes = {};
      this.classList = {toggle() {}};
      this.style = {setProperty() {}};
      this.files = [];
      this.value = '';
      this.disabled = true;
    }
    addEventListener(name, listener) { this.listeners[name] = listener; }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    append(...items) { for (const item of items) { item.parent = this; this.children.push(item); } }
    replaceChildren(...items) { this.children = []; this.append(...items); }
    getBoundingClientRect() { return {left: 0, top: 0, width: 360, height: 174}; }
    setPointerCapture() {}
    focus() { this.focused = true; }
    emit(name, event = {}) { return this.listeners[name]?.({preventDefault() {}, ...event}); }
  }

  const ids = ['csv', 'check', 'run', 'message', 'history', 'clouds', 'upload-mode', 'design-mode',
    'upload-source', 'design-source', 'profile-duration', 'profile-maximum', 'profile-plots',
    'point-label', 'point-part', 'point-time', 'point-force', 'add-point', 'remove-point',
    'experiment', 'preview', 'preview-title', 'preview-download', 'preview-status', 'preview-content', 'preview-body', 'preview-body-mode', 'preview-tendon',
    'preview-cursor', 'preview-time', 'preview-position', 'preview-force',
    'preview-position-title', 'preview-motor', 'preview-cloud', 'preview-cloud-section'];
  const elements = Object.fromEntries(ids.map(id => [id, new Element()]));
  elements['profile-duration'].value = '0.5';
  elements['profile-maximum'].value = '1';
  elements['preview-body-mode'].value = 'displacement';
  elements['point-part'].options = [new Element(), new Element(), new Element()];
  elements['point-part'].value = 'anchor';
  const document = {
    querySelector: selector => elements[selector.slice(1)],
    createElement: () => new Element(),
    createElementNS: () => new Element(),
    createTextNode: text => ({textContent: text}),
  };
  let nextTimer = 0, checkedFile, submittedFile;
  const run = {id: 'a'.repeat(32), filename: 'result & plot.csv', created: '2026-01-01T00:00:00Z',
    status: 'complete', result_available: true, result_size_bytes: 200};
  const resultCsv = 'elapsed_s,frame,arm_L3_x_m,arm_L3_y_m,arm_L3_z_m,tendon_1_target_kgf,tendon_1_load_kgf,tendon_1_position_steps,point_cloud_count\r\n' +
    '0,"world,first",0.1,0.2,0.3,0,0.02,0,\r\n' +
    '0.1,"world\n""two""",0.15,0.25,0.35,0.5,0.4,5,3\r\n' +
    '0.2,world,0.2,0.3,0.4,,0.1,10,\r\n';
  const timers = new Map();
  const fetch = async (url, options = {}) => {
    if (url.endsWith('/status')) return {ok: true, json: async () => ({state: 'ready'})};
    if (url.endsWith('/runs')) return {ok: true, json: async () => ({runs: [run]})};
    if (url.endsWith('/result.csv')) return new Response(resultCsv);
    if (url.endsWith('/validate')) {
      checkedFile = options.body;
      return {ok: true, json: async () => ({rows: 8, duration_s: 0.5})};
    }
    if (url.endsWith('/run')) {
      submittedFile = options.body;
      return {ok: true, json: async () => ({complete: true})};
    }
    throw Error(`Unexpected request: ${url}`);
  };
  const context = {
    document, fetch, File, TextDecoder, URLSearchParams, window: {location: {hash: ''}, addEventListener() {}},
    setTimeout(fn, delay) { const id = ++nextTimer; if (delay < 2000) timers.set(id, fn); return id; },
    clearTimeout(id) { timers.delete(id); },
  };
  const settle = async () => {
    for (let i = 0; i < 5; i++) {
      await new Promise(setImmediate);
      const pending = [...timers.values()];
      timers.clear();
      pending.forEach(fn => fn());
    }
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, 'panel.js'), 'utf8'), context);
  await settle();
  const actions = elements.history.children[0].children[1];
  assert.equal(actions.children[0].textContent, 'Preview');
  assert.equal(actions.children[1].textContent, 'Download CSV');
  assert.equal(actions.children[0].target, '_blank');
  assert.equal(actions.children[0].rel, 'noopener');
  assert.equal(actions.children[0].href, `/experiment-panel#preview=${run.id}&name=result+%26+plot.csv`);
  const previewContext = {...context, window: {location: {hash: '#' + actions.children[0].href.split('#')[1]}, addEventListener() {}}};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, 'panel.js'), 'utf8'), previewContext);
  await settle();
  assert.equal(elements.experiment.hidden, true);
  assert.equal(elements.preview.hidden, false);
  assert.equal(elements['preview-title'].textContent, 'result & plot.csv');
  assert.equal(elements['preview-download'].href, `/api/experiment/runs/${run.id}/result.csv`);
  assert.equal(elements['preview-status'].textContent, '3 samples.');
  assert.equal(elements['preview-body'].value, 'arm_L3');
  assert.equal(elements['preview-tendon'].value, 'tendon_1');
  assert.equal(elements['preview-cloud-section'].hidden, false);
  assert.equal(elements['preview-position'].children[0].attributes.role, 'img');
  assert.match(elements['preview-position-title'].textContent, /displacement/);
  elements['preview-body-mode'].value = 'position';
  elements['preview-body-mode'].emit('change');
  assert.equal(elements['preview-position-title'].textContent, 'Body position (m)');
  const cursorLine = elements['preview-position'].children[0].children.at(-1);
  const initialCursor = cursorLine.attributes.x1;
  elements['preview-cursor'].value = '0.1';
  elements['preview-cursor'].emit('input');
  assert.equal(elements['preview-time'].textContent, '0.1 s');
  assert.notEqual(cursorLine.attributes.x1, initialCursor);
  elements['upload-mode'].emit('keydown', {key: 'ArrowRight'});
  await settle();
  assert.equal(elements['design-mode'].attributes['aria-selected'], 'true');
  assert.equal(elements['upload-mode'].attributes['aria-selected'], 'false');
  assert.equal(elements['design-source'].hidden, false);
  assert.equal(elements['upload-source'].hidden, true);
  assert.equal(elements['design-mode'].tabIndex, 0);
  assert.equal(elements['upload-mode'].tabIndex, -1);
  assert.equal(elements['design-mode'].focused, true);
  assert.equal(elements.run.disabled, true);
  assert.equal(elements.check.textContent, '');

  const cards = elements['profile-plots'].children;
  assert.equal(cards.length, 6);
  const checkbox = cards[0].children[0].children[0];
  checkbox.checked = true;
  checkbox.emit('change');
  await settle();
  assert.equal(elements.run.disabled, false);
  checkbox.checked = false;
  checkbox.emit('change');
  await settle();
  assert.equal(elements.run.disabled, true);
  assert.equal(elements.check.textContent, '');
  for (const [index, x, y] of [[0, 190, 79], [5, 114, 45.5]]) {
    const plot = cards[index].children[1];
    plot.emit('pointerdown', {pointerId: 1, clientX: x, clientY: y});
    plot.emit('pointerup', {pointerId: 1});
    await settle();
  }
  assert.equal(elements.run.disabled, false);
  assert.equal(checkedFile.name, 'custom-profile.csv');
  const [header, ...rows] = (await checkedFile.text()).trim().split('\n').map(row => row.split(','));
  assert.deepEqual(header, ['time_s', 'tendon_1', 'tendon_2', 'tendon_3', 'tendon_4', 'tendon_5', 'tendon_6']);
  const times = rows.map(row => Number(row[0]));
  assert.equal(times[0], 0);
  assert.equal(times.at(-1), 0.5);
  assert.ok(times.every((time, index) => !index || time > times[index - 1]));
  assert.equal(rows.find(row => Number(row[0]) === 0.25)[1], '0.5000');
  assert.equal(rows.find(row => Number(row[0]) === 0.125)[6], '0.7500');
  assert.ok(rows.every(row => row.slice(2, 6).every(value => value === '')));

  const first = cards[0].children[1];
  first.emit('pointerdown', {pointerId: 1, clientX: 190, clientY: 79});
  first.emit('pointerup', {pointerId: 1});
  await settle();
  const before = Number(rows.find(row => Number(row[0]) === 0.3)[1]);
  first.emit('pointerdown', {pointerId: 1, clientX: 241, clientY: 79});
  first.emit('pointermove', {pointerId: 1, clientX: 260, clientY: 39});
  first.emit('pointerup', {pointerId: 1});
  await settle();
  assert.equal(elements['point-part'].value, 'out');
  elements['point-part'].value = 'anchor';
  elements['point-part'].emit('change');
  elements['point-part'].value = 'out';
  elements['point-part'].emit('change');
  assert.ok(Number(elements['point-force'].value) > 0.5);
  const moved = (await checkedFile.text()).trim().split('\n').slice(1).map(row => row.split(','));
  assert.ok(Number(moved.find(row => Number(row[0]) === 0.3)[1]) > before);
  assert.ok(moved.every(row => Number(row[1]) >= 0 && Number(row[1]) <= 1));
  assert.ok(moved.every(row => row.slice(2, 6).every(value => value === '')));
  elements['point-time'].value = '0.49';
  elements['point-time'].emit('input');
  await settle();
  assert.equal(elements.run.disabled, true);
  elements['point-force'].value = '0.85';
  elements['point-force'].emit('input');
  await settle();
  assert.equal(elements.run.disabled, true);
  assert.match(elements.check.textContent, /between neighboring points/);
  elements['point-time'].value = '0.36';
  elements['point-time'].emit('input');
  await settle();
  assert.equal(elements.run.disabled, false);
  const priorForce = Number((await checkedFile.text()).split('\n').map(row => row.split(','))
    .find(row => Number(row[0]) === 0.3)[1]);
  elements['point-force'].value = '0.9';
  elements['point-force'].emit('input');
  await settle();
  const edited = Number((await checkedFile.text()).split('\n').map(row => row.split(','))
    .find(row => Number(row[0]) === 0.3)[1]);
  assert.ok(edited > priorForce);
  elements['point-part'].value = 'anchor';
  elements['point-part'].emit('change');
  await elements.run.emit('click');
  assert.equal(submittedFile, checkedFile);

  elements['point-time'].value = '0';
  elements['point-time'].emit('input');
  await settle();
  assert.equal(elements.run.disabled, true);
  assert.match(elements.check.textContent, /between neighboring points/);
  elements['point-time'].value = '0.125';
  elements['point-time'].emit('input');
  await settle();
  assert.equal(elements.run.disabled, false);

  elements['point-force'].value = '-1';
  elements['point-force'].emit('input');
  await settle();
  assert.equal(elements.run.disabled, true);
  assert.match(elements.check.textContent, /nonnegative/);

  for (const index of [0, 5]) {
    const checkbox = cards[index].children[0].children[0];
    checkbox.checked = false;
    checkbox.emit('change');
  }
  elements['profile-duration'].value = '0.1';
  elements['profile-duration'].emit('input');
  const thirdCheckbox = cards[2].children[0].children[0];
  thirdCheckbox.checked = true;
  thirdCheckbox.emit('change');
  const third = cards[2].children[1];
  third.emit('pointerdown', {pointerId: 1, clientX: 139.33, clientY: 146});
  third.emit('pointermove', {pointerId: 1, clientX: 139.33, clientY: 12});
  third.emit('pointerup', {pointerId: 1});
  await settle();
  const shortCurve = (await checkedFile.text()).trim().split('\n').slice(1).map(row => row.split(','));
  assert.ok(shortCurve.length >= 20);
  assert.ok(Math.abs(Number(shortCurve.find(row => Number(row[0]) === 0.05)[3]) - 0.375) < 0.001);
  assert.ok(shortCurve.every(row => row[1] === '' && row[2] === '' && row[4] === '' && row[5] === '' && row[6] === ''));

  const upload = new File(['time_s,tendon_1\n0,0\n1,0\n'], 'manual.csv', {type: 'text/csv'});
  elements.csv.files = [upload];
  elements['design-mode'].emit('keydown', {key: 'Home'});
  await settle();
  assert.equal(elements['upload-mode'].attributes['aria-selected'], 'true');
  assert.equal(elements['upload-source'].hidden, false);
  assert.equal(elements['design-source'].hidden, true);
  assert.equal(elements.run.disabled, false);
  await elements.run.emit('click');
  assert.equal(submittedFile, upload);
});
