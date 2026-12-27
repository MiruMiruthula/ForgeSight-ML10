document.querySelectorAll('.meter i').forEach(i => requestAnimationFrame(() => i.style.width = i.dataset.w + '%'));

const filter = document.getElementById('filter');
if (filter) filter.addEventListener('input', () => {
  const q = filter.value.toLowerCase();
  document.querySelectorAll('#filtered .item').forEach(r => r.hidden = !r.textContent.toLowerCase().includes(q));
});

const holder = document.getElementById('series');
if (holder) {
  const data = JSON.parse(holder.textContent);
  const NS = 'http://www.w3.org/2000/svg';
  const make = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    parent.appendChild(e);
    return e;
  };
  function draw(upto) {
    document.querySelectorAll('.chart').forEach(box => {
      const all = data[box.dataset.key], W = Math.max(box.clientWidth, 280), H = 200, L = 42, B = 22;
      const known = all.filter(v => v !== null);
      let lo = box.dataset.key === 'risk' ? 0 : Math.min(...known), hi = box.dataset.key === 'risk' ? 1 : Math.max(...known);
      if (!known.length) { box.textContent = 'No readings'; return; }
      if (hi === lo) hi = lo + 1;
      const x = i => L + i / Math.max(1, all.length - 1) * (W - L - 6);
      const y = v => 6 + (1 - (v - lo) / (hi - lo)) * (H - B - 6);
      box.textContent = '';
      const svg = make(box, 'svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': box.dataset.key + ' over time'});
      [lo, (lo + hi) / 2, hi].forEach(v => {
        make(svg, 'line', {x1: L, x2: W, y1: y(v), y2: y(v), stroke: '#1f3350'});
        make(svg, 'text', {x: 0, y: y(v) + 4, fill: '#93a8c4', 'font-size': 11}, v.toFixed(box.dataset.key === 'risk' ? 1 : 1));
      });
      data.event.slice(0, upto).forEach((ev, i) => {
        if (ev !== 'none') make(svg, 'line', {x1: x(i), x2: x(i), y1: 6, y2: H - B, stroke: ev === 'corrective' ? '#f43f5e' : '#34d399', 'stroke-dasharray': '4 3'});
      });
      let path = '', pen = false;
      all.slice(0, upto).forEach((v, i) => {
        if (v === null) { pen = false; return; }
        path += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`;
        pen = true;
      });
      make(svg, 'path', {d: path, fill: 'none', stroke: box.dataset.color, 'stroke-width': 1.6});
      make(svg, 'text', {x: L, y: H - 6, fill: '#93a8c4', 'font-size': 11}, data.time[0]);
      make(svg, 'text', {x: W - 4, y: H - 6, fill: '#93a8c4', 'font-size': 11, 'text-anchor': 'end'}, data.time[data.time.length - 1]);
    });
  }
  const pos = document.getElementById('pos');
  if (pos) {
    const n = data.time.length, button = document.getElementById('play');
    let timer = null;
    pos.max = n;
    const show = () => {
      const i = Number(pos.value) - 1;
      draw(i + 1);
      document.getElementById('rt').textContent = data.time[i];
      document.getElementById('rr').textContent = data.risk[i] === null ? '–' : Math.round(data.risk[i] * 100) + '%';
      document.getElementById('ra').textContent = data.alert[i] ? 'ALERT' : 'No alert';
    };
    const stop = () => { clearInterval(timer); timer = null; button.textContent = 'Play'; };
    button.addEventListener('click', () => {
      if (timer) return stop();
      if (Number(pos.value) >= n) pos.value = 1;
      button.textContent = 'Pause';
      timer = setInterval(() => { pos.value = Math.min(n, Number(pos.value) + 3); show(); if (Number(pos.value) >= n) stop(); }, 80);
    });
    pos.addEventListener('input', show);
    pos.value = n;
    show();
  } else {
    draw(data.time.length);
    window.addEventListener('resize', () => draw(data.time.length));
  }
}
