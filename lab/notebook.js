'use strict';

(() => {
  const reader = document.getElementById('notebook-reader');
  if (!reader) return;
  const entries = [...reader.querySelectorAll('.reader-view')];
  const back = reader.querySelector('[data-reader-return]');
  const defaultBack = back.getAttribute('href');
  const signed = (n, decimals) => (n > 0 ? '+' : '') + n.toFixed(decimals);

  // The text output carries the same comparisons for non-visual readers.
  // All chart labels are constants and all values come from numeric inputs.
  function bars(rows, min, max, digits) {
    const x = value => 108 + (value - min) / (max - min) * 224;
    return `<svg viewBox="0 0 416 158">
      <line class="axis" x1="${x(0)}" y1="8" x2="${x(0)}" y2="150"/>
      ${rows.map(([name, value, color], i) => {
        const y = 31 + 48 * i;
        return `<text x="0" y="${y + 5}">${name}</text>
          <rect x="108" y="${y - 9}" width="224" height="18" class="track"/>
          <rect x="${Math.min(x(0), x(value))}" y="${y - 9}" width="${Math.abs(x(value) - x(0))}" height="18" class="${color}"/>
          <text x="415" y="${y + 5}" text-anchor="end">${value.toFixed(digits)}</text>`;
      }).join('')}
    </svg>`;
  }

  // Draw both functions on a common scale. The vertical line marks the slider value.
  function curves(lo, hi, selected, axis, series, decimals) {
    const xs = Array.from({length: 101}, (_, i) => lo + (hi - lo) * i / 100);
    const ys = series.flatMap(s => xs.map(s.fn));
    const max = Math.max(0, ...ys), min = Math.min(0, ...ys);
    const x = n => 64 + 340 * (n - lo) / (hi - lo);
    const y = n => 17 + 106 * (max - n) / (max - min);
    return `<svg viewBox="0 0 416 158">
      <path class="axis" d="M64 17V123 M64 ${y(0)}H404"/>
      ${[max, min].map(n => `<text x="56" y="${y(n) + 4}" text-anchor="end">${n.toFixed(decimals)}</text>`).join('')}
      <text x="64" y="150">${lo}</text><text x="234" y="150" text-anchor="middle">${axis}</text>
      <text x="406" y="150" text-anchor="end">${hi}</text>
      <path class="cursor" d="M${x(selected)} 10V130"/>
      ${series.map(({fn, color}) => `
        <polyline class="${color}" points="${xs.map(n => x(n) + ',' + y(fn(n))).join(' ')}"/>
        <circle class="${color}" cx="${x(selected)}" cy="${y(fn(selected))}" r="5"/>
      `).join('')}
    </svg><div class="legend">${series.map(s => `<span class="${s.color}">${s.label}</span>`).join('')}</div>`;
  }

  const views = {
    forgetting(score) {
      const { correct, margin } = calculations.forgetting(score);
      const result = margin === 0 ? 'Tie. The old class wins by the tie rule.' :
        correct ? 'The true class still wins.' : 'The new class wins.';
      return {
        chart: bars([['True class', 2, 'blue'], ['Old rival', 1.6, 'gray'], ['New class', score, 'green']], 0, 4, 1),
        text: `${result} Old scores stay at 2.0 and 1.6. Margin = ${signed(margin, 1)}.`
      };
    },
    lora(scale) {
      return {
        chart: curves(0.5, 4, scale, 'Factor scale', [
          { fn: () => 1, color: 'blue', label: 'Initial weight' },
          { fn: calculations.lora, color: 'green', label: 'After one step' }
        ], 1),
        text: `The weight goes from 1 to ${calculations.lora(scale).toFixed(5)}. At balanced scale c = 1 it reaches 0.81.`
      };
    },
    curvature(k, length) {
      const { linear, actual } = calculations.curvature(k, length);
      const extent = Math.max(-linear, Math.abs(actual));
      return {
        chart: bars([['Predicted', linear, 'blue'], ['Actual', actual, 'green'], ['Error', actual - linear, 'gray']],
          -extent, Math.max(extent, actual - linear), 5),
        text: `Predicted ΔL = ${linear.toFixed(5)}. Actual ΔL = ${signed(actual, 5)}. ${actual > 0 ? 'The loss rises.' : actual === 0 ? 'The loss is unchanged.' : 'The loss falls.'}`
      };
    },
    memory(percent) {
      const gain = calculations.memory(percent);
      return {
        chart: bars([['Helpful', percent * 0.1, 'blue'], ['Misleading', (percent - 100) * 0.2, 'gray'], ['Net change', gain, 'green']], -20, 10, 1),
        text: `Expected change = ${signed(gain, 1)} percentage points. A gain requires more than two thirds of hints to be useful.`
      };
    },
    cost(n, recurring) {
      const { baseline, memory, firstSaving } = calculations.cost(n, recurring);
      return {
        chart: curves(0, 150, n, 'Uses', [
          { fn: count => calculations.cost(count, recurring).baseline, color: 'blue', label: 'Baseline' },
          { fn: count => calculations.cost(count, recurring).memory, color: 'green', label: 'With memory' }
        ], 0),
        text: `Baseline ${baseline} units. With memory ${memory}. ${firstSaving ? 'First saving at use ' + firstSaving + '.' : 'No break-even at this cost.'}`
      };
    }
  };

  // Keep the slider state when moving between a note and its worked example.
  function prepareDemo(panel) {
    const inputs = [...panel.querySelectorAll('input')];
    const render = views[panel.dataset.demo];
    function update() {
      const { chart, text } = render(...inputs.map(input => input.valueAsNumber));
      inputs.forEach(input => { input.previousElementSibling.textContent = input.value; });
      panel.querySelector('.plot').innerHTML = chart;
      panel.querySelector('output').textContent = text;
    }
    panel.addEventListener('input', update);
    panel.querySelector('button').addEventListener('click', () => {
      inputs.forEach(input => { input.value = input.defaultValue; });
      update();
    });
    update();
  }

  const prepared = new WeakSet();
  function followLink() {
    const target = entries.find(entry => entry.id === location.hash.slice(1));
    reader.hidden = !target;
    for (const entry of entries) entry.hidden = entry !== target;
    if (!target) return;

    back.setAttribute('href', location.search ? '#list' : defaultBack);
    back.textContent = location.search ? '← Back to list' : '← Notebook list';
    const panel = target.querySelector('[data-demo]');
    if (panel && !prepared.has(panel)) {
      prepareDemo(panel);
      prepared.add(panel);
    }
    // Let the archive finish switching views before positioning this page.
    requestAnimationFrame(() => {
      if (reader.hidden || target.hidden || location.hash !== '#' + target.id) return;
      target.querySelector('h1').focus({ preventScroll: true });
      reader.scrollIntoView({ block: 'start' });
    });
  }

  window.addEventListener('hashchange', followLink);
  followLink();
})();
