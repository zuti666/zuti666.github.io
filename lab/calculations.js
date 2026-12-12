'use strict';
const calculations = {
  lora(c) {
    const w = (1/c - 0.1*c)*(c - 0.1/c);
    return 'Initial w = 1 at every scale. After SGD (η = 0.1), w = ' + w.toFixed(4) + '. Balanced reference 0.8100.';
  },
  curvature(k,h) {
    const predicted = -0.01*h, actual = predicted + k*h*h/2;
    return 'Slope 0.01, step −' + h + '. Predicted ΔL = ' + predicted.toFixed(5) + ', actual ΔL = ' + (Math.abs(actual)<1e-12?0:actual).toFixed(5) + (actual>1e-12?' (sign reversal).':'.');
  },
  forgetting(x) {
    return 'Old scores 2.0 and 1.6. Masked prediction correct. Full prediction ' + (x>2?'wrong.':x===2?'correct by old-first tie rule.':'correct.');
  },
  memory(p) {
    const gain = 0.3*p-20;
    return 'Useful +10 pp, misleading −20 pp. Expected change ' + (gain>0?'+':'') + gain.toFixed(1) + ' percentage points.';
  },
  cost(n,r) {
    return 'Baseline ' + 12*n + ' units. Memory ' + (120+n*r) + ' including 120 upfront. ' + (r>=12?'No break-even.':'First saving at use ' + (Math.floor(120/(12-r))+1) + '.');
  }
};
for (const [key, compute] of Object.entries(calculations)) {
  const panel = document.getElementById('demo-'+key);
  const inputs = Array.from(panel.querySelectorAll('input'));
  function update() {
    inputs.forEach(input => input.nextElementSibling.textContent = input.value);
    panel.querySelector('output').textContent = compute(...inputs.map(input => Number(input.value)));
  }
  panel.addEventListener('input', update);
  update();
}

