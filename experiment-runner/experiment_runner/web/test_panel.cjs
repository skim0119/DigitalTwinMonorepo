const assert = require('node:assert/strict');
const {File} = require('node:buffer');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

test('drawn profiles submit the checked CSV with other tendons idle', async () => {
  class Element {
    constructor() {
      this.children = [];
      this.listeners = {};
      this.attributes = {};
      this.classList = {toggle() {}};
      this.files = [];
      this.value = '';
      this.disabled = true;
    }
    addEventListener(name, listener) { this.listeners[name] = listener; }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    append(...items) { this.children.push(...items); }
    replaceChildren(...items) { this.children = items; }
    getBoundingClientRect() { return {left: 0, top: 0, width: 360, height: 174}; }
    setPointerCapture() {}
    focus() { this.focused = true; }
    emit(name, event = {}) { return this.listeners[name]?.({preventDefault() {}, ...event}); }
  }

  const ids = ['csv', 'check', 'run', 'message', 'history', 'clouds', 'upload-mode', 'design-mode',
    'upload-source', 'design-source', 'profile-duration', 'profile-maximum', 'profile-plots',
    'point-label', 'point-time', 'point-force', 'add-point', 'remove-point'];
  const elements = Object.fromEntries(ids.map(id => [id, new Element()]));
  elements['profile-duration'].value = '0.5';
  elements['profile-maximum'].value = '1';
  const document = {
    querySelector: selector => elements[selector.slice(1)],
    createElement: () => new Element(),
    createElementNS: () => new Element(),
    createTextNode: text => ({textContent: text}),
  };
  let nextTimer = 0, checkedFile, submittedFile;
  const timers = new Map();
  const fetch = async (url, options = {}) => {
    if (url.endsWith('/status')) return {ok: true, json: async () => ({state: 'ready'})};
    if (url.endsWith('/runs')) return {ok: true, json: async () => ({runs: []})};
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
    document, fetch, File,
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

  const cards = elements['profile-plots'].children;
  assert.equal(cards.length, 6);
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
  await elements.run.emit('click');
  assert.equal(submittedFile, checkedFile);

  elements['point-time'].value = '0';
  elements['point-time'].emit('input');
  await settle();
  assert.equal(elements.run.disabled, true);
  assert.match(elements.check.textContent, /between its neighboring points/);
  elements['point-time'].value = '0.125';
  elements['point-time'].emit('input');
  await settle();
  assert.equal(elements.run.disabled, false);

  elements['point-force'].value = '-1';
  elements['point-force'].emit('input');
  await settle();
  assert.equal(elements.run.disabled, true);
  assert.match(elements.check.textContent, /nonnegative/);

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
