import Plotly from 'plotly.js-dist-min';

const WS_URL = (location.protocol === 'https:' ? 'wss://' : 'ws://') +
  (location.hostname || 'localhost') + ':8000/ws/stream';
const API_BASE = (location.protocol === 'https://' ? 'https://' : 'http://') +
  (location.hostname || 'localhost') + ':8000/api';

const state = {
  ws: null,
  connected: false,
  paused: false,
  lastFrameTime: 0,
  eventBaseline: 0,
  lastPeakDetected: 0,
};

const chartLayoutBase = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(0,5,16,1)',
  font: {
    family: 'Consolas, monospace',
    color: '#7a9fc4',
    size: 11,
  },
  margin: { t: 10, r: 50, b: 40, l: 60 },
  xaxis: {
    title: { text: '时间 (s)', font: { color: '#00e5ff' } },
    gridcolor: 'rgba(60,120,180,0.15)',
    zerolinecolor: 'rgba(60,120,180,0.3)',
    tickfont: { color: '#7a9fc4' },
    showspikes: true,
    spikemode: 'across',
    spikecolor: '#00e5ff',
    spikethickness: 1,
  },
  yaxis: {
    title: { text: '光纤距离 (m)', font: { color: '#3a8bff' } },
    gridcolor: 'rgba(60,120,180,0.15)',
    zerolinecolor: 'rgba(60,120,180,0.3)',
    tickfont: { color: '#7a9fc4' },
    autorange: 'reversed',
    showspikes: true,
    spikemode: 'across',
    spikecolor: '#3a8bff',
    spikethickness: 1,
  },
  hoverlabel: {
    bgcolor: 'rgba(8,20,38,0.95)',
    bordercolor: '#00e5ff',
    font: { color: '#d8f0ff', family: 'Consolas' },
  },
};

const energyLayoutBase = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(0,5,16,1)',
  font: { family: 'Consolas, monospace', color: '#7a9fc4', size: 10 },
  margin: { t: 5, r: 10, b: 25, l: 40 },
  xaxis: {
    gridcolor: 'rgba(60,120,180,0.1)',
    zeroline: false,
    tickfont: { color: '#7a9fc4', size: 9 },
  },
  yaxis: {
    title: { text: 'RMS 能量', font: { color: '#00e5ff', size: 10 } },
    gridcolor: 'rgba(60,120,180,0.1)',
    zerolinecolor: 'rgba(60,120,180,0.3)',
    tickfont: { color: '#7a9fc4', size: 9 },
  },
};

let waterfallData = [{
  type: 'heatmap',
  x: [],
  y: [],
  z: [],
  zmin: -0.5,
  zmax: 0.5,
  colorscale: 'balance',
  showscale: true,
  colorbar: {
    title: { text: '应变率', font: { color: '#00e5ff', size: 10 }, side: 'right' },
    tickfont: { color: '#7a9fc4', size: 9 },
    thickness: 14,
    len: 0.85,
  },
  hoverongaps: false,
  connectgaps: false,
}];

let energyData = [{
  type: 'scattergl',
  mode: 'lines',
  x: [],
  y: [],
  line: { color: '#00e5ff', width: 1.5, shape: 'spline' },
  fill: 'tozeroy',
  fillcolor: 'rgba(0,229,255,0.12)',
  hoverinfo: 'x+y',
}];

async function initCharts() {
  await Plotly.newPlot('waterfallChart', waterfallData, {
    ...chartLayoutBase,
    title: undefined,
  }, {
    responsive: true,
    displaylogo: false,
    displayModeBar: true,
    modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
  });

  await Plotly.newPlot('energyProfile', energyData, energyLayoutBase, {
    responsive: true,
    displaylogo: false,
    displayModeBar: false,
  });
}

function updateWaterfall(payload) {
  if (state.paused) return;

  const colorScale = document.getElementById('colorScale').value.split(',').map(Number);
  const colorMap = document.getElementById('colorMap').value;

  const update = {
    x: [payload.x],
    y: [payload.y],
    z: [payload.z],
    zmin: [colorScale[0]],
    zmax: [colorScale[1]],
    colorscale: [colorMap],
  };

  Plotly.react('waterfallChart', [{
    ...waterfallData[0],
    ...update,
    x: payload.x,
    y: payload.y,
    z: payload.z,
    zmin: colorScale[0],
    zmax: colorScale[1],
    colorscale: colorMap,
  }], {
    ...chartLayoutBase,
    xaxis: {
      ...chartLayoutBase.xaxis,
      range: [payload.x[0], payload.x[payload.x.length - 1]],
    },
    yaxis: {
      ...chartLayoutBase.yaxis,
      range: [payload.y[payload.y.length - 1], payload.y[0]],
    },
  }, {
    responsive: true,
    displaylogo: false,
  });
}

function updateEnergyProfile(payload) {
  const z = payload.z;
  if (!z || !z.length || !z[0].length) return;

  const yAxis = payload.y;
  const rms = z.map(row => {
    let sumSq = 0;
    for (const v of row) sumSq += v * v;
    return Math.sqrt(sumSq / row.length);
  });

  Plotly.react('energyProfile', [{
    type: 'scattergl',
    mode: 'lines',
    x: yAxis,
    y: rms,
    line: { color: '#00e5ff', width: 1.5, shape: 'spline' },
    fill: 'tozeroy',
    fillcolor: 'rgba(0,229,255,0.12)',
  }], {
    ...energyLayoutBase,
    xaxis: {
      ...energyLayoutBase.xaxis,
      title: { text: '距离 (m)', font: { color: '#3a8bff', size: 10 } },
    },
  }, { responsive: true, displaylogo: false, displayModeBar: false });

  let maxIdx = 0;
  let maxVal = -Infinity;
  let sum = 0;
  for (let i = 0; i < rms.length; i++) {
    if (rms[i] > maxVal) { maxVal = rms[i]; maxIdx = i; }
    sum += rms[i];
  }

  document.getElementById('peakPos').textContent =
    yAxis[maxIdx] ? yAxis[maxIdx].toFixed(1) + ' m' : '-- m';
  document.getElementById('peakAmp').textContent = maxVal.toExponential(2);
  document.getElementById('avgEnergy').textContent = (sum / rms.length).toExponential(2);

  detectAndLogEvents(yAxis, rms, payload);
}

function detectAndLogEvents(yAxis, rms, payload) {
  const eventCount = payload.event_count || 0;
  if (eventCount > state.eventBaseline) {
    const diff = eventCount - state.eventBaseline;
    state.eventBaseline = eventCount;
    for (let i = 0; i < diff; i++) {
      logEvent('info', '系统', '检测到声纹事件注入');
    }
  }

  const avg = rms.reduce((a, b) => a + b, 0) / rms.length;
  const std = Math.sqrt(rms.reduce((s, v) => s + (v - avg) ** 2, 0) / rms.length);
  const threshold = avg + 5 * std;

  for (let i = 0; i < rms.length; i++) {
    if (rms[i] > threshold && (Date.now() - state.lastPeakDetected) > 2000) {
      state.lastPeakDetected = Date.now();
      const pos = yAxis[i] || 0;
      const freqHint = (rms[i] / avg);
      let type = 'ev-info', tagName = '异常振动';
      if (freqHint > 8) { type = 'ev-gas'; tagName = '疑似气体泄漏'; }
      else if (freqHint > 5) { type = 'ev-liquid'; tagName = '疑似液体泄漏'; }
      else { type = 'ev-knock'; tagName = '疑似机械敲击'; }

      logEvent(type, tagName, `@ ${pos.toFixed(0)} m · 强度 ${rms[i].toExponential(2)}`);
      break;
    }
  }
}

function updateStatus(payload) {
  document.getElementById('fpsValue').textContent = (payload.fps || 0).toFixed(1) + ' FPS';
  document.getElementById('frameCount').textContent = '#' + (payload.frame_index || 0);
  document.getElementById('eventCount').textContent = payload.event_count || 0;
  document.getElementById('pipelineLen').textContent =
    (payload.pipeline_length_m / 1000).toFixed(2) + ' km';
  document.getElementById('streamStatus').textContent =
    payload.mode === 'simulator' ? '模拟数据' : (payload.mode || '运行');
  document.getElementById('procInfo').textContent =
    `处理耗时: ${payload.processing_time_ms || 0} ms · ` +
    `时间窗: ${(payload.time_window_s || 0).toFixed(2)} s · ` +
    `应变率峰值: ${(payload.strain_abs_max || 0).toExponential(2)}`;

  const fk = payload.fk_filter || {};
  document.getElementById('fkNoisePct').textContent =
    (fk.noise_energy_rejected_pct ?? '--') + (fk.noise_energy_rejected_pct != null ? ' %' : '');
  document.getElementById('fkProcTime').textContent =
    (fk.processing_time_ms ?? '--') + (fk.processing_time_ms != null ? ' ms' : '');
}

function logEvent(type, tagName, message) {
  const log = document.getElementById('eventLog');
  const li = document.createElement('li');
  li.className = type;
  const now = new Date();
  const t = now.toTimeString().slice(0, 8) + '.' +
    String(now.getMilliseconds()).padStart(3, '0');
  li.innerHTML =
    `<span class="time">${t}</span>` +
    `<span class="tag">${tagName}</span>` +
    `<span class="msg">${message}</span>`;
  log.insertBefore(li, log.firstChild);
  while (log.children.length > 50) log.removeChild(log.lastChild);
}

function connectWS() {
  setConnStatus('connecting', '连接中...');
  try {
    state.ws = new WebSocket(WS_URL);
  } catch (e) {
    setConnStatus('disconnected', '连接失败');
    setTimeout(connectWS, 3000);
    return;
  }

  state.ws.onopen = () => {
    state.connected = true;
    setConnStatus('connected', '已连接');
    logEvent('ev-info', '系统', 'WebSocket 数据流已连接');
  };

  state.ws.onclose = () => {
    state.connected = false;
    setConnStatus('disconnected', '已断开');
    logEvent('ev-info', '系统', '连接断开，3 秒后自动重连');
    setTimeout(connectWS, 3000);
  };

  state.ws.onerror = (e) => {
    console.error('WS error:', e);
  };

  state.ws.onmessage = (evt) => {
    try {
      const payload = JSON.parse(evt.data);
      if (payload.type === 'welcome') {
        return;
      }
      if (payload.z && payload.x && payload.y) {
        updateWaterfall(payload);
        updateEnergyProfile(payload);
        updateStatus(payload);
      }
    } catch (e) {
      console.error('Parse error:', e);
    }
  };
}

function setConnStatus(stateName, text) {
  const dot = document.getElementById('connDot');
  const t = document.getElementById('connText');
  dot.className = 'dot ' + stateName;
  t.textContent = text;
}

async function apiCall(method, path, body) {
  const opts = {
    method,
    headers: { 'Content-Type': 'application/json' },
  };
  if (body) opts.body = JSON.stringify(body);
  const r = await fetch(API_BASE + path, opts);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

function bindControls() {
  document.getElementById('btnStart').onclick = async () => {
    await apiCall('POST', '/control', { action: 'start' });
    logEvent('ev-info', '系统', '已启动数据流');
  };
  document.getElementById('btnStop').onclick = async () => {
    await apiCall('POST', '/control', { action: 'stop' });
    logEvent('ev-info', '系统', '已停止数据流');
  };

  document.getElementById('btnPause').onclick = (e) => {
    state.paused = !state.paused;
    e.target.textContent = state.paused ? '▶ 继续' : '⏸ 暂停';
  };
  document.getElementById('btnReset').onclick = () => {
    Plotly.relayout('waterfallChart', { 'xaxis.autorange': true, 'yaxis.autorange': true });
  };

  const fi = document.getElementById('frameInterval');
  const fiVal = document.getElementById('frameIntervalVal');
  fi.oninput = async () => {
    fiVal.textContent = fi.value + ' ms';
    await apiCall('POST', '/control', {
      action: 'configure', frame_interval: Number(fi.value) / 1000,
    });
  };

  const ei = document.getElementById('eventInterval');
  const eiVal = document.getElementById('eventIntervalVal');
  ei.oninput = async () => {
    eiVal.textContent = ei.value + ' s';
    await apiCall('POST', '/control', {
      action: 'configure', auto_event_interval: Number(ei.value),
    });
  };

  document.getElementById('btnInject').onclick = async () => {
    const et = document.getElementById('eventType').value;
    const pos = Number(document.getElementById('eventPos').value);
    try {
      const r = await apiCall('POST', '/control', {
        action: 'inject_event', event_type: et, fiber_position_m: pos,
      });
      logEvent(
        et === 'gas_leak' ? 'ev-gas' : (et === 'liquid_leak' ? 'ev-liquid' : 'ev-knock'),
        r.event_type,
        `手动注入 @ ${r.fiber_position_m.toFixed(0)} m`
      );
    } catch (e) {
      logEvent('ev-info', '错误', '请先启动数据流');
    }
  };

  document.getElementById('colorScale').onchange = () => {
    const cs = document.getElementById('colorScale').value.split(',').map(Number);
    const cm = document.getElementById('colorMap').value;
    Plotly.restyle('waterfallChart', { zmin: cs[0], zmax: cs[1], colorscale: cm });
  };
  document.getElementById('colorMap').onchange = () => {
    document.getElementById('colorScale').onchange();
  };

  // ── FK 扇形滤波控件 ──────────────────────────
  const fkEnabled = document.getElementById('fkEnabled');
  const fkVelocity = document.getElementById('fkVelocity');
  const fkVelocityVal = document.getElementById('fkVelocityVal');
  const fkSmooth = document.getElementById('fkSmooth');
  const fkSmoothVal = document.getElementById('fkSmoothVal');
  const fkLowFloor = document.getElementById('fkLowFloor');
  const fkLowFloorVal = document.getElementById('fkLowFloorVal');
  const fkAdaptive = document.getElementById('fkAdaptive');

  let fkDebounceTimer = null;
  const applyFkConfig = (updates) => {
    clearTimeout(fkDebounceTimer);
    fkDebounceTimer = setTimeout(async () => {
      try {
        await apiCall('POST', '/fk-filter/update', updates);
      } catch (e) {
        console.warn('FK filter update failed:', e);
      }
    }, 150);
  };

  fkEnabled.onchange = () => {
    const enabled = fkEnabled.checked;
    applyFkConfig({ enabled });
    logEvent('ev-info', 'f-k滤波', `${enabled ? '已启用' : '已关闭'}扇形速度滤波`);
  };

  fkVelocity.oninput = () => {
    const val = Number(fkVelocity.value);
    fkVelocityVal.textContent = val + ' m/s';
    applyFkConfig({ velocity_threshold: val });
  };

  fkSmooth.oninput = () => {
    const val = Number(fkSmooth.value);
    fkSmoothVal.textContent = val.toFixed(2);
    applyFkConfig({ fan_angle_smooth: val });
  };

  fkLowFloor.oninput = () => {
    const val = Number(fkLowFloor.value);
    fkLowFloorVal.textContent = val.toFixed(1) + ' Hz';
    applyFkConfig({ low_floor_hz: val });
  };

  fkAdaptive.onchange = () => {
    const enabled = fkAdaptive.checked;
    applyFkConfig({ adaptive_threshold: enabled });
    logEvent('ev-info', 'f-k滤波', `自适应阈值 ${enabled ? '开启' : '关闭'}`);
  };
}

window.addEventListener('DOMContentLoaded', async () => {
  await initCharts();
  bindControls();
  connectWS();
});
