# ruff: noqa: E501
"""Dashboard HTML autocontenido (sin CDNs externos) servido por FastAPI en /dashboard."""

from __future__ import annotations

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SIS MLOps · Dashboard de Pronóstico</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --forecast: #f59e0b;
      --ok: #22c55e;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: #0b1120;
      border-bottom: 1px solid var(--border);
      padding: 1rem 2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 1rem;
    }
    header h1 { margin: 0; font-size: 1.25rem; }
    header .links a {
      color: var(--accent);
      text-decoration: none;
      margin-left: 1rem;
      font-size: 0.9rem;
    }
    main { max-width: 1240px; margin: 0 auto; padding: 1.5rem; }
    .kpis {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }
    .kpi {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.2rem;
    }
    .kpi .label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi .value { font-size: 1.5rem; font-weight: 700; margin-top: 0.25rem; }
    .section {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      margin-bottom: 1.5rem;
    }
    .section h2 { margin: 0 0 1rem; font-size: 1.1rem; }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 0.9rem;
      align-items: end;
      margin-bottom: 1rem;
    }
    .field { display: flex; flex-direction: column; gap: 0.3rem; }
    .field label { font-size: 0.8rem; color: var(--muted); }
    select, input, button {
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.5rem 0.75rem;
      font-size: 0.95rem;
    }
    button {
      background: var(--accent);
      color: #0f172a;
      font-weight: 600;
      border: none;
      cursor: pointer;
    }
    button:hover { filter: brightness(1.08); }
    #chart-wrap {
      width: 100%;
      overflow-x: auto;
      background: #0b1120;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.75rem;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 1rem;
      font-size: 0.9rem;
    }
    th, td {
      text-align: left;
      padding: 0.55rem 0.75rem;
      border-bottom: 1px solid var(--border);
    }
    th { color: var(--muted); font-weight: 600; }
    .gallery {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 1rem;
    }
    .chart-card {
      background: #0b1120;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.75rem;
    }
    .chart-card h3 { margin: 0 0 0.5rem; font-size: 0.92rem; color: var(--muted); }
    .chart-card img {
      width: 100%;
      height: auto;
      border-radius: 6px;
      cursor: zoom-in;
      background: #fff;
    }
    .legend { display: flex; gap: 1.25rem; font-size: 0.85rem; color: var(--muted); margin-bottom: 0.5rem; }
    .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
    .status-msg { color: var(--muted); font-size: 0.9rem; margin-top: 0.5rem; }
    dialog {
      background: #0b1120;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem;
      max-width: 92vw;
    }
    dialog::backdrop { background: rgba(0, 0, 0, 0.75); }
    dialog img { max-width: 88vw; max-height: 82vh; background: #fff; border-radius: 6px; }
  </style>
</head>
<body>
  <header>
    <h1>SIS MLOps · Panel de Pronóstico y Gráficas</h1>
    <div class="links">
      <a href="/docs" target="_blank">Swagger API (/docs)</a>
      <a href="/health" target="_blank">Health (/health)</a>
    </div>
  </header>

  <main>
    <section class="kpis" id="kpis">
      <div class="kpi"><div class="label">Estado API</div><div class="value" id="kpi-status">...</div></div>
      <div class="kpi"><div class="label">Algoritmo</div><div class="value" id="kpi-algo">...</div></div>
      <div class="kpi"><div class="label">WAPE Core (Test)</div><div class="value" id="kpi-wape">...</div></div>
      <div class="kpi"><div class="label">R² Core (Test)</div><div class="value" id="kpi-r2">...</div></div>
      <div class="kpi"><div class="label">Último mes entrenado</div><div class="value" id="kpi-last">...</div></div>
    </section>

    <section class="section">
      <h2>Simulador Interactivo: Histórico + Pronóstico Futuro</h2>
      <div class="controls">
        <div class="field">
          <label for="sel-region">Región</label>
          <select id="sel-region"></select>
        </div>
        <div class="field">
          <label for="sel-nivel">Nivel EESS</label>
          <select id="sel-nivel"></select>
        </div>
        <div class="field">
          <label for="inp-horizon">Horizonte (meses)</label>
          <input id="inp-horizon" type="number" min="1" max="24" value="6" style="width:110px" />
        </div>
        <button id="btn-run" type="button">Generar pronóstico</button>
      </div>

      <div class="legend">
        <span><span class="dot" style="background:var(--accent)"></span>Histórico real (últimos 24 meses)</span>
        <span><span class="dot" style="background:var(--forecast)"></span>Pronóstico XGBoost</span>
      </div>
      <div id="chart-wrap">Cargando gráfica...</div>
      <div class="status-msg" id="forecast-msg"></div>
      <table id="forecast-table" style="display:none">
        <thead>
          <tr><th>Periodo</th><th>Paso</th><th>Atenciones pronosticadas</th></tr>
        </thead>
        <tbody></tbody>
      </table>
    </section>

    <section class="section">
      <h2>Gráficas de Evaluación del Modelo</h2>
      <div class="gallery" id="eval-gallery"></div>
    </section>

    <section class="section">
      <h2>Gráficas de Análisis Exploratorio (EDA)</h2>
      <div class="gallery" id="eda-gallery"></div>
    </section>
  </main>

  <dialog id="img-dialog">
    <div style="text-align:right;margin-bottom:0.5rem">
      <button type="button" onclick="document.getElementById('img-dialog').close()">Cerrar</button>
    </div>
    <img id="dialog-img" alt="Vista ampliada" />
  </dialog>

  <script>
    const fmt = (n) => new Intl.NumberFormat('es-PE', { maximumFractionDigits: 0 }).format(n);

    function openZoom(src) {
      const dlg = document.getElementById('img-dialog');
      document.getElementById('dialog-img').src = src;
      dlg.showModal();
    }

    function renderGallery(containerId, items) {
      const el = document.getElementById(containerId);
      el.innerHTML = '';
      for (const item of items) {
        const card = document.createElement('div');
        card.className = 'chart-card';
        card.innerHTML = `<h3>${item.title}</h3><img src="${item.url}" alt="${item.title}" loading="lazy" />`;
        const img = card.querySelector('img');
        img.addEventListener('click', () => openZoom(item.url));
        img.addEventListener('error', () => {
          card.innerHTML = `<h3>${item.title}</h3><p class="status-msg">Aún no generada (${item.url})</p>`;
        });
        el.appendChild(card);
      }
    }

    function renderSvgChart(history, predictions) {
      const wrap = document.getElementById('chart-wrap');
      const points = [
        ...history.map((d) => ({ x: d.periodo.slice(0, 7), y: d.atenciones, type: 'hist' })),
        ...predictions.map((d) => ({ x: d.periodo.slice(0, 7), y: d.predicted_atenciones, type: 'pred' })),
      ];
      if (!points.length) {
        wrap.innerHTML = '<p class="status-msg">Sin datos para graficar.</p>';
        return;
      }
      const W = 960, H = 320, padL = 78, padR = 24, padT = 22, padB = 46;
      const ys = points.map((p) => p.y);
      const minY = Math.min(...ys) * 0.92;
      const maxY = Math.max(...ys) * 1.06 || 1;
      const sx = (i) => padL + (i / Math.max(points.length - 1, 1)) * (W - padL - padR);
      const sy = (v) => padT + (1 - (v - minY) / Math.max(maxY - minY, 1)) * (H - padT - padB);

      const histIdx = points.map((p, i) => ({ ...p, i })).filter((p) => p.type === 'hist');
      const predIdx = points.map((p, i) => ({ ...p, i })).filter((p) => p.type === 'pred');
      const predWithBridge = histIdx.length ? [histIdx[histIdx.length - 1], ...predIdx] : predIdx;

      const pathHist = histIdx.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.i).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
      const pathPred = predWithBridge.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.i).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');

      let grid = '';
      for (let g = 0; g <= 4; g++) {
        const v = minY + (g / 4) * (maxY - minY);
        const y = sy(v);
        grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`;
        grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="11">${fmt(v)}</text>`;
      }

      const stepLabel = Math.max(1, Math.ceil(points.length / 10));
      let xLabels = '';
      points.forEach((p, i) => {
        if (i % stepLabel === 0 || i === points.length - 1) {
          xLabels += `<text x="${sx(i)}" y="${H - 14}" text-anchor="middle" fill="#94a3b8" font-size="11">${p.x}</text>`;
        }
      });

      const dotsHist = histIdx.map((p) => `<circle cx="${sx(p.i)}" cy="${sy(p.y)}" r="3" fill="#38bdf8"><title>${p.x}: ${fmt(p.y)}</title></circle>`).join('');
      const dotsPred = predIdx.map((p) => `<circle cx="${sx(p.i)}" cy="${sy(p.y)}" r="4.5" fill="#f59e0b"><title>${p.x} (pronóstico): ${fmt(p.y)}</title></circle>`).join('');

      wrap.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" width="100%" height="320" role="img" aria-label="Gráfica de histórico y pronóstico">
          ${grid}
          ${xLabels}
          <path d="${pathHist}" fill="none" stroke="#38bdf8" stroke-width="2.5" />
          <path d="${pathPred}" fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="6 4" />
          ${dotsHist}
          ${dotsPred}
        </svg>`;
    }

    async function runForecast() {
      const region = document.getElementById('sel-region').value;
      const nivel = document.getElementById('sel-nivel').value;
      const horizon = Number(document.getElementById('inp-horizon').value) || 3;
      const msg = document.getElementById('forecast-msg');
      msg.textContent = 'Calculando pronóstico...';

      try {
        const [histRes, predRes] = await Promise.all([
          fetch(`/history?region=${encodeURIComponent(region)}&nivel_eess=${encodeURIComponent(nivel)}&months=24`),
          fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ horizon, region, nivel_eess: nivel }),
          }),
        ]);
        if (!predRes.ok) {
          const err = await predRes.json();
          msg.textContent = err.detail || 'Error al generar pronóstico.';
          return;
        }
        const histData = histRes.ok ? await histRes.json() : { points: [] };
        const predData = await predRes.json();
        renderSvgChart(histData.points || [], predData.predictions || []);

        const tbody = document.querySelector('#forecast-table tbody');
        tbody.innerHTML = (predData.predictions || [])
          .map((p) => `<tr><td>${p.periodo.slice(0, 7)}</td><td>+${p.horizon_step} mes(es)</td><td><strong>${fmt(p.predicted_atenciones)}</strong></td></tr>`)
          .join('');
        document.getElementById('forecast-table').style.display = 'table';
        msg.textContent = `${region} · Nivel ${nivel} · Modelo ${predData.model_version}`;
      } catch (e) {
        msg.textContent = 'Error de conexión con la API.';
      }
    }

    async function init() {
      try {
        const [hRes, iRes, sRes] = await Promise.all([
          fetch('/health'),
          fetch('/model/info'),
          fetch('/series'),
        ]);
        if (hRes.ok) {
          const h = await hRes.json();
          const el = document.getElementById('kpi-status');
          el.textContent = h.status.toUpperCase();
          el.style.color = h.model_loaded ? 'var(--ok)' : 'var(--forecast)';
        }
        if (iRes.ok) {
          const info = await iRes.json();
          document.getElementById('kpi-algo').textContent = info.algorithm;
          const wape = info.metrics.test_core_wape ?? info.metrics.wape;
          const r2 = info.metrics.test_core_r2;
          document.getElementById('kpi-wape').textContent = wape != null ? `${(wape * 100).toFixed(2)} %` : '-';
          document.getElementById('kpi-r2').textContent = r2 != null ? r2.toFixed(4) : '-';
          document.getElementById('kpi-last').textContent = (info.last_train_period || '').slice(0, 7);
        }
        if (sRes.ok) {
          const s = await sRes.json();
          const selR = document.getElementById('sel-region');
          const selN = document.getElementById('sel-nivel');
          selR.innerHTML = (s.regions || []).map((r) => `<option value="${r}">${r}</option>`).join('');
          selN.innerHTML = (s.niveles || []).map((n) => `<option value="${n}">${n}</option>`).join('');
          if ((s.niveles || []).includes('I')) selN.value = 'I';
          if ((s.regions || []).length) await runForecast();
        }
      } catch (e) {
        document.getElementById('forecast-msg').textContent = 'Error inicializando dashboard.';
      }

      renderGallery('eval-gallery', [
        { title: 'Real vs. Predicho (Holdout Test)', url: '/reports/evaluation/actual_vs_predicted.png' },
        { title: 'Comparación WAPE vs. Baselines', url: '/reports/evaluation/wape_vs_baselines.png' },
        { title: 'Top 12 Variables Más Importantes', url: '/reports/evaluation/feature_importances.png' },
      ]);
      renderGallery('eda-gallery', [
        { title: 'Tendencia Mensual Nacional', url: '/reports/eda/national_trend.png' },
        { title: 'Volumen por Nivel EESS', url: '/reports/eda/volume_by_nivel.png' },
        { title: 'Top 10 Regiones', url: '/reports/eda/top_regions.png' },
        { title: 'Estacionalidad Mensual', url: '/reports/eda/monthly_seasonality.png' },
      ]);
    }

    document.getElementById('btn-run').addEventListener('click', runForecast);
    init();
  </script>
</body>
</html>
"""
