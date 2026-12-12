'use strict';

// The page and the dependency-free Node tests use the same numerical models.
const calculations = {
  forgetting(newScore) {
    const margin = 2 - newScore;
    return { margin, correct: margin >= 0 };
  },
  lora(c) {
    return (1 / c - 0.1 * c) * (c - 0.1 / c);
  },
  curvature(k, length) {
    const linear = -0.01 * length;
    const actual = linear + 0.5 * k * length ** 2;
    return { linear, actual: Math.abs(actual) < 1e-12 ? 0 : actual };
  },
  memory(percent) {
    return 0.3 * percent - 20;
  },
  cost(uses, recurring) {
    return {
      baseline: 12 * uses,
      memory: 120 + recurring * uses,
      firstSaving: recurring < 12 ? Math.floor(120 / (12 - recurring)) + 1 : null
    };
  }
};

if (typeof module !== 'undefined') module.exports = calculations;
