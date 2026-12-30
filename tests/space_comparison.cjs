// Exercise the shipped comparison without a server, private files or an audio device.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const read = file => fs.readFileSync('output/cutline-huggingface/space/' + file, 'utf8');
const page = read('index.html');
assert.doesNotMatch(page, /<(?:audio|video|iframe|embed|object|form|link|img)\b|<script\s+[^>]*src\s*=|data:(?:audio|video)\//i);
const scripts = [...page.matchAll(/<script>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length, 1);

const elements = {context: {}, verdict: {}};
for (const [, key, options] of page.matchAll(/<select id="(grid|tier|base)">(.*?)<\/select>/gs)) {
  const values = [...options.matchAll(/<option value="([^"]+)"/g)].map(m => m[1]);
  elements[key] = {
    value: values[0], values,
    addEventListener(type, callback) { assert.equal(type, 'change'); this.change = callback; }
  };
}
const buttons = [...page.matchAll(/<button [^>]*data-delay="(\d+)"/g)].map(([, delay]) => ({
  dataset: {delay},
  setAttribute(key, value) { this[key] = value; }
}));
assert.deepEqual(buttons.map(b => b.dataset.delay), ['100', '250', '500']);
const document = {
  getElementById(key) { assert.ok(Object.hasOwn(elements, key), key); return elements[key]; },
  querySelectorAll(query) { assert.equal(query, '[data-delay]'); return buttons; }
};
vm.runInNewContext(scripts[0][1], {document}, {timeout: 2000});

// The aggregate export has unquoted identifiers and numbers only.
const csv = read('aggregate.csv').trim();
assert.ok(!csv.includes('"'));
const [header, ...lines] = csv.split(/\r?\n/);
const fields = header.split(',');
const rows = new Map();
for (const line of lines) {
  const values = line.split(',');
  assert.equal(values.length, fields.length);
  const row = Object.fromEntries(fields.map((name, i) => [name, values[i]]));
  const key = [row.edit_ms, row.delay_ms, row.role].join('/');
  assert.ok(!rows.has(key));
  rows.set(key, row);
}
const {grid, tier, base} = elements;
let states = 0;
for (const edit of grid.values) for (const mode of tier.values) for (const reference of base.values) {
  for (const [control, value] of [[grid, edit], [tier, mode], [base, reference]]) {
    control.value = value;
    control.change();
  }
  for (const button of buttons) {
    button.onclick();
    const delay = button.dataset.delay;
    const row = role => rows.get([edit, delay, role].join('/'));
    const fast = row('fast-' + mode);
    const before = row(['thin', 'slow'].includes(reference) ? reference + '-' + mode : reference);
    const prior = row('prior');
    assert.ok(fast && prior && before);
    assert.deepEqual(buttons.filter(b => b['aria-pressed'] === 'true'), [button]);
    const within = [prior, before].every(old => +fast.ordinary_fp <= +old.ordinary_fp &&
                                                 +fast.soundalike_fp <= +old.soundalike_fp);
    const verdict = !within ? 'Over limit' : fast.on_time === before.on_time ? 'Tied' : 'In limits';
    assert.ok(button.innerHTML.includes('<b>' + fast.on_time + '</b>'));
    assert.ok(button.innerHTML.includes(verdict));
    const html = elements.verdict.innerHTML;
    assert.doesNotMatch(html, /undefined|NaN|Infinity/);
    for (const record of [fast, before]) {
      const pct = (100 * record.on_time / record.targets).toFixed(1);
      assert.ok(html.includes('<b>' + record.on_time + ' · ' + pct + '%</b>'));
    }
    const counts = [...html.matchAll(/<tr><th scope="row">[^<]+<\/th><td>(\d+)<\/td><td class="[^"]*">(\d+)<\/td>/g)];
    const metrics = ['ordinary_fp', 'soundalike_fp', 'unmatched_on_positives', 'whole_word', 'fully_audible'];
    assert.deepEqual(counts.map(m => m.slice(1)), metrics.map(key => [before[key], fast[key]]));
    states++;
  }
}
assert.equal(states, 72);
console.log('Space comparison verified against aggregate.csv across all', states, 'settings.');
