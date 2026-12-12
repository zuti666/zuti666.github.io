'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { forgetting, lora, curvature, memory, cost } = require('../lab/calculations.js');

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-10, `${actual} ≠ ${expected}`);
}

test('adding a candidate flips the winner only above the old score', () => {
  assert.equal(forgetting(1.9).correct, true);
  assert.deepEqual(forgetting(2), { margin: 0, correct: true });
  assert.equal(forgetting(2.1).correct, false);
  close(forgetting(2.1).margin, -0.1);
});

test('factor gradients are evaluated before either factor is changed', () => {
  close(lora(0.5), 0.585);
  close(lora(1), 0.81);
  close(lora(2), 0.585);
  close(lora(4), -0.59625);
});

test('rank-one example has equal step lengths and losses but different directions', () => {
  // Row-major entries of (B - ηGAᵀ)(A - ηBᵀG) - BA at G = [[0, 1], [1, 0]].
  function step(c) {
    const a = [c, -0.1 / c], b = [1 / c, -0.1 * c];
    return [b[0] * a[0] - 1, b[0] * a[1], b[1] * a[0], b[1] * a[1]];
  }
  const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
  const loss = ([a, b, c, d]) => (a*a + (b+1)**2 + (c+1)**2 + d*d) / 2;
  const u = step(2), v = step(0.5);
  close(dot(u, u), dot(v, v));
  close(dot(u, v) / dot(u, u), 0.0201 / 0.160725);
  close(loss(u), loss(v));
});

test('linear prediction, exact tie and sign reversal', () => {
  close(curvature(0, 0.1).actual, -0.001);
  assert.equal(curvature(0.2, 0.1).actual, 0);
  close(curvature(1, 0.1).linear, -0.001);
  close(curvature(1, 0.1).actual, 0.004);
  close(curvature(1, 0.05).actual, 0.00075);
});

test('relevance is measured in percent and gain in percentage points', () => {
  for (const [percent, gain] of [[0, -20], [60, -2], [66, -0.2], [67, 0.1], [100, 10]]) {
    close(memory(percent), gain);
  }
});

test('a tie is not a saving, including at the boundary of the slider', () => {
  assert.deepEqual(cost(30, 8), { baseline: 360, memory: 360, firstSaving: 31 });
  assert.deepEqual(cost(31, 8), { baseline: 372, memory: 368, firstSaving: 31 });
  assert.equal(cost(120, 11).firstSaving, 121);
  for (let r = 2; r <= 16; r++) {
    const first = cost(1, r).firstSaving;
    if (r >= 12) assert.equal(first, null);
    for (let n = 1; n <= 150; n++) {
      const result = cost(n, r);
      assert.equal(result.memory < result.baseline, first !== null && n >= first);
    }
  }
});
