/**
 * FCIP Dual Dashboard Overview & Independent Monitoring (Fraud & AML)
 * Supports independent Dual Dataset Selector, reactive KPIs, risk distributions, and pattern telemetry.
 */
'use strict';

let currentFraudSummary = null;
let currentAmlSummary = null;

function formatMonitorCount(n) {
  return new Intl.NumberFormat('id-ID').format(Number(n) || 0);
}

function renderFraudRiskBars(high, medium, low, hasPredictions, statusMessage = '') {
  const wrap = $('#fraudRiskChartWrap');
  if (!wrap) return;
  const items = [
    ['High & Critical (≥ 60%)', high, 'var(--red)'],
    ['Medium (30% – 59%)', medium, 'var(--amber)'],
    ['Low (< 30%)', low, 'var(--green)']
  ];
  const max = Math.max(1, ...items.map(x => x[1]));
  wrap.innerHTML = '<div style="display:grid;gap:12px;padding:4px 0">' +
    items.map(([label, value, color]) => `<div>
      <div style="display:flex;justify-content:space-between;gap:10px;margin-bottom:5px;font-size:10px">
        <span style="color:var(--muted)">${label}</span><strong class="mono" style="color:var(--text)">${formatMonitorCount(value)}</strong>
      </div>
      <div style="height:4px;border-radius:2px;background:var(--bg-secondary);overflow:hidden">
        <span style="display:block;height:100%;width:${value ? Math.max(1, value/max*100) : 0}%;background:${color};border-radius:2px"></span>
      </div>
    </div>`).join('') + `</div>${statusMessage ? `<p class="muted" style="font-size:10px;margin:10px 0 0">${escapeHtml(statusMessage)}</p>` : hasPredictions ? '' : '<p class="muted" style="font-size:10px;margin:10px 0 0">Belum ada prediksi pada dataset ini; distribusi bernilai 0.</p>'}`;
}

function renderAmlRiskBars(critical, high, medium, low, hasPredictions, statusMessage = '') {
  const wrap = $('#amlRiskChartWrap');
  if (!wrap) return;
  const items = [
    ['Critical Risk (≥ 80%)', critical, 'var(--red)'],
    ['High Risk (60% – 79%)', high, 'var(--amber)'],
    ['Medium Risk (30% – 59%)', medium, 'var(--accent-soft)'],
    ['Low Risk (< 30%)', low, 'var(--green)']
  ];
  const max = Math.max(1, ...items.map(x => x[1]));
  wrap.innerHTML = '<div style="display:grid;gap:12px;padding:4px 0">' +
    items.map(([label, value, color]) => `<div>
      <div style="display:flex;justify-content:space-between;gap:10px;margin-bottom:5px;font-size:10px">
        <span style="color:var(--muted)">${label}</span><strong class="mono" style="color:var(--text)">${formatMonitorCount(value)}</strong>
      </div>
      <div style="height:4px;border-radius:2px;background:var(--bg-secondary);overflow:hidden">
        <span style="display:block;height:100%;width:${value ? Math.max(1, value/max*100) : 0}%;background:${color};border-radius:2px"></span>
      </div>
    </div>`).join('') + `</div>${statusMessage ? `<p class="muted" style="font-size:10px;margin:10px 0 0">${escapeHtml(statusMessage)}</p>` : hasPredictions ? '' : '<p class="muted" style="font-size:10px;margin:10px 0 0">Belum ada prediksi pada dataset ini; distribusi bernilai 0.</p>'}`;
}

function renderFraudPatterns(patterns, statusMessage = '') {
  const list = $('#fraudPatternsList');
  if (!list) return;
  if (!patterns || !patterns.length) {
    list.innerHTML = `<div class="empty-state" style="padding:16px 0;text-align:center;color:var(--muted)">${escapeHtml(statusMessage || 'Belum ada data pola fraud pada batch ini.')}</div>`;
    return;
  }
  const max = Math.max(1, patterns[0].count || 1);
  const colors = ['var(--red)', 'var(--amber)', 'var(--amber)', 'var(--cyan)', 'var(--green)'];
  list.innerHTML = patterns.map((p, i) => `
    <div class="sla-item">
      <div class="sla-label"><span>${escapeHtml(p.pattern || 'Pattern')}</span><strong>${formatMonitorCount(p.count || 0)} alert</strong></div>
      <div class="meter"><span style="width:${Math.max(2, (p.count || 0)/max*100)}%;background:${colors[i] || 'var(--cyan)'}"></span></div>
    </div>
  `).join('');
}

function renderTrendChart(wrapId, peakId, trend, color, predictionsAvailable, statusMessage = '') {
  const wrap = $(`#${wrapId}`);
  const peak = $(`#${peakId}`);
  if (!wrap) return;

  const points = (Array.isArray(trend) ? trend : []).map(point => ({
    date: String(point.date || ''),
    count: Math.max(0, Number(point.count) || 0)
  }));
  const chartPoints = points.length ? points : Array.from({ length: 10 }, () => ({ date: '', count: 0 }));
  const maxCount = Math.max(0, ...points.map(point => point.count));
  const baseline = 178;
  const top = 26;
  const coords = chartPoints.map((point, index) => {
    const x = chartPoints.length === 1 ? 310 : 12 + index * (596 / (chartPoints.length - 1));
    const y = maxCount ? baseline - (point.count / maxCount) * (baseline - top) : baseline;
    return { ...point, x, y };
  });
  const linePath = coords.map((point, index) => `${index ? 'L' : 'M'}${point.x.toFixed(1)} ${point.y.toFixed(1)}`).join(' ');
  const areaPath = `${linePath} L${coords[coords.length - 1].x.toFixed(1)} ${baseline} L${coords[0].x.toFixed(1)} ${baseline} Z`;
  const markers = coords.map(point => `<circle cx="${point.x.toFixed(1)}" cy="${point.y.toFixed(1)}" r="2.5" fill="currentColor"><title>${escapeHtml(point.date || 'Tanpa tanggal')}: ${formatMonitorCount(point.count)}</title></circle>`).join('');
  const labelIndexes = points.length ? [...new Set([0, Math.floor((points.length - 1) / 2), points.length - 1])] : [];
  const dateLabels = labelIndexes.map(index => {
    const point = coords[index];
    const anchor = index === 0 ? 'start' : index === points.length - 1 ? 'end' : 'middle';
    return `<text x="${point.x.toFixed(1)}" y="207" text-anchor="${anchor}" fill="var(--muted)" font-size="9">${escapeHtml(point.date.slice(5) || point.date)}</text>`;
  }).join('');

  wrap.innerHTML = `<svg viewBox="0 0 620 220" role="img" aria-label="Tren prediksi alert berdasarkan waktu transaksi" preserveAspectRatio="none" style="color:${color}">
    <g stroke="var(--border-subtle)" stroke-width="1">
      <line x1="12" y1="38" x2="608" y2="38"/><line x1="12" y1="78" x2="608" y2="78"/>
      <line x1="12" y1="118" x2="608" y2="118"/><line x1="12" y1="158" x2="608" y2="158"/>
      <line x1="12" y1="${baseline}" x2="608" y2="${baseline}"/>
    </g>
    <path d="${areaPath}" fill="currentColor" fill-opacity=".08"/>
    <path d="${linePath}" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
    ${markers}${dateLabels}
  </svg>`;

  if (peak) {
    if (statusMessage) {
      peak.textContent = statusMessage;
    } else if (!points.length) {
      peak.textContent = predictionsAvailable ? 'Tanggal tren tidak tersedia' : 'Tidak ada data prediksi';
    } else if (!predictionsAvailable) {
      peak.textContent = 'Belum ada prediksi tersimpan';
    } else {
      const maxPoint = points.reduce((best, point) => point.count > best.count ? point : best, points[0]);
      peak.textContent = maxPoint.count
        ? `Puncak ${formatMonitorCount(maxPoint.count)} alert · ${maxPoint.date}`
        : 'Tidak ada alert flagged pada tanggal yang tersedia';
    }
  }
}

function renderAmlModelMetricsPanel(metrics) {
  const status = $('#amlModelStatus');
  const list = $('#amlMetricsList');
  if (!list) return;
  if (!metrics || typeof metrics !== 'object') {
    if (status) status.textContent = 'Metrik N/A';
    list.innerHTML = '<div class="empty-state" style="padding:12px 0">Metrik evaluasi model tidak tersedia.</div>';
    return;
  }
  if (status) status.textContent = 'Evaluasi Tersimpan';

  const report = metrics.classification_report || {};
  const rows = [
    ['Test Accuracy', report.accuracy],
    ['Precision (Suspicious)', metrics.precision_suspicious],
    ['Recall (Suspicious)', metrics.recall_suspicious],
    ['F1 (Suspicious)', metrics.f1_suspicious ?? metrics.test_f1_suspicious]
  ].filter(([, value]) => value !== null && value !== undefined && Number.isFinite(Number(value)));
  if (!rows.length) {
    if (status) status.textContent = 'Metrik N/A';
    list.innerHTML = '<div class="empty-state" style="padding:12px 0">File evaluasi tidak berisi metrik yang dapat ditampilkan.</div>';
    return;
  }

  list.innerHTML = rows.map(([label, rawValue], index) => {
    const percent = Math.max(0, Math.min(100, Number(rawValue) * 100));
    const colorClass = index === 0 ? 'green' : index === 2 ? 'amber' : '';
    return `<div class="sla-item">
      <div class="sla-label"><span>${label}</span><strong>${percent.toFixed(1)}%</strong></div>
      <div class="meter ${colorClass}"><span style="width:${percent.toFixed(1)}%"></span></div>
    </div>`;
  }).join('') + `<p class="muted" style="font-size:9px;margin-top:8px">Data uji: ${formatMonitorCount(metrics.test_rows || 0)} baris</p>`;
}

function updateLiveClock() {
  const el = $('#dashLiveTime');
  if (!el) return;
  const now = new Date();
  el.textContent = now.toLocaleString('id-ID', {
    weekday: 'short',
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit'
  }) + ' WIB';
}

function updateUserInfoHeader() {
  try {
    const uStr = localStorage.getItem('fcip_user') || sessionStorage.getItem('fcip_user');
    if (uStr) {
      const u = JSON.parse(uStr);
      const nameEl = $('#dashCurrentUserName');
      if (nameEl) nameEl.textContent = u.full_name || u.name || u.email || 'Pengguna FCIP';
      const roleEl = $('#dashCurrentUserRole');
      if (roleEl) {
        const r = (u.role || 'analyst').toUpperCase();
        roleEl.textContent = r;
      }
    }
  } catch(e) {}
}

function updateCombinedOverview() {
  const fTotal = Number(currentFraudSummary?.total_transactions) || 0;
  const aTotal = Number(currentAmlSummary?.total_transactions) || 0;
  const sameBatch = currentFraudSummary && currentAmlSummary
    && currentFraudSummary.upload_id === currentAmlSummary.upload_id;
  const totalTx = sameBatch ? Math.max(fTotal, aTotal) : fTotal + aTotal;

  const fAlerts = Number(currentFraudSummary?.total_fraud_alerts) || 0;
  const aAlerts = Number(currentAmlSummary?.total_aml_alerts) || 0;

  const fHigh = (Number(currentFraudSummary?.critical_risk) || 0) + (Number(currentFraudSummary?.high_risk) || 0);
  const aHigh = (Number(currentAmlSummary?.critical_risk) || 0) + (Number(currentAmlSummary?.high_risk) || 0);
  const totalHigh = fHigh + aHigh;

  const fAcct = Number(currentFraudSummary?.accounts_with_alerts) || 0;
  const aAcct = Number(currentAmlSummary?.accounts_with_alerts) || 0;

  const datasetIds = [
    currentFraudSummary?.upload_id || currentFraudSummary?.latest_upload?.dataset_id,
    currentAmlSummary?.upload_id || currentAmlSummary?.latest_upload?.dataset_id
  ].filter(Boolean);
  const activeDatasetsCount = new Set(datasetIds).size;

  const elTotalDatasets = $('#gOverviewTotalDatasets');
  if (elTotalDatasets) elTotalDatasets.textContent = formatMonitorCount(activeDatasetsCount);

  const elTotalTx = $('#gOverviewTotalTx');
  if (elTotalTx) elTotalTx.textContent = formatMonitorCount(totalTx);

  const elFraudAlerts = $('#gOverviewFraudAlerts');
  if (elFraudAlerts) elFraudAlerts.textContent = currentFraudSummary && !currentFraudSummary.empty_state ? formatMonitorCount(fAlerts) : '0';

  const elAmlAlerts = $('#gOverviewAmlAlerts');
  if (elAmlAlerts) elAmlAlerts.textContent = currentAmlSummary && !currentAmlSummary.empty_state ? formatMonitorCount(aAlerts) : '0';

  const elAccounts = $('#gOverviewAccounts');
  if (elAccounts) elAccounts.textContent = formatMonitorCount(fAcct + aAcct);

  const elHighRisk = $('#gOverviewHighRisk');
  if (elHighRisk) elHighRisk.textContent = formatMonitorCount(totalHigh);

  const notice = $('#globalDataNotice');
  if (notice) {
    const fName = currentFraudSummary?.active_dataset?.dataset_name || (currentFraudSummary?.empty_state ? 'Belum ada Fraud dataset' : 'Fraud Batch');
    const aName = currentAmlSummary?.active_dataset?.dataset_name || (currentAmlSummary?.empty_state ? 'Belum ada AML dataset' : 'AML Batch');
    notice.innerHTML = `<strong>DUAL DATASET MONITORING:</strong> Fraud: <code>${escapeHtml(fName)}</code> | AML: <code>${escapeHtml(aName)}</code>. Sinkronisasi aktif pada ${formatMonitorCount(totalTx)} total transaksi.`;
  }
}

async function loadFraudDashboard(uploadId) {
  const token = localStorage.getItem('fcip_token') || sessionStorage.getItem('fcip_token');
  const headers = {'Accept': 'application/json'};
  if (token) headers['Authorization'] = `Bearer ${token}`;

  let url = '/api/dashboard/summary?type=FRAUD';
  if (uploadId) url += `&upload_id=${encodeURIComponent(uploadId)}`;

  try {
    const res = await fetch(url, { headers });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);
    currentFraudSummary = data;

    const total = Number(data.total_transactions) || 0;
    const alerts = Number(data.total_fraud_alerts) || 0;
    const critical = Number(data.critical_risk) || 0;
    const high = Number(data.high_risk) || 0;
    const medium = Number(data.medium_risk) || 0;
    const low = Number(data.low_risk) || 0;

    $('#fraudTotalCount') && ($('#fraudTotalCount').textContent = formatMonitorCount(total));
    $('#fraudAlertsCard') && ($('#fraudAlertsCard').textContent = formatMonitorCount(alerts));
    $('#fraudHighCount') && ($('#fraudHighCount').textContent = formatMonitorCount(critical + high));
    $('#fraudMedCount') && ($('#fraudMedCount').textContent = formatMonitorCount(medium));
    $('#fraudLowCount') && ($('#fraudLowCount').textContent = formatMonitorCount(low));
    $('#fraudRiskChartTotal') && ($('#fraudRiskChartTotal').textContent = `Total transaksi: ${formatMonitorCount(total)}`);
    $('#fraudRiskChartThreshold') && ($('#fraudRiskChartThreshold').textContent = 'Skala risiko: 0–100%');

    renderFraudRiskBars(critical + high, medium, low, Boolean(data.predictions_available));
    renderFraudPatterns(data.patterns || []);
    renderTrendChart('fraudTrendChartWrap', 'fraudTrendPeak', data.trend, 'var(--red)', Boolean(data.predictions_available));

    updateCombinedOverview();
  } catch(err) {
    console.warn('Failed to load Fraud dashboard:', err);
    const errorMessage = `Gagal memuat data: ${err.message || String(err)}`;
    renderFraudRiskBars(0, 0, 0, false, errorMessage);
    renderFraudPatterns([], errorMessage);
    renderTrendChart('fraudTrendChartWrap', 'fraudTrendPeak', [], 'var(--red)', false, errorMessage);
    const notice = $('#globalDataNotice');
    if (notice && !currentFraudSummary && !currentAmlSummary) {
      notice.innerHTML = `<strong style="color:var(--red)">Peringatan Koneksi FCIP:</strong> Gagal memuat data Fraud (${escapeHtml(err.message || String(err))}). Periksa status API dan token login.`;
    }
  }
}

async function loadAmlDashboard(uploadId) {
  const token = localStorage.getItem('fcip_token') || sessionStorage.getItem('fcip_token');
  const headers = {'Accept': 'application/json'};
  if (token) headers['Authorization'] = `Bearer ${token}`;

  let url = '/api/dashboard/summary?type=AML';
  if (uploadId) url += `&upload_id=${encodeURIComponent(uploadId)}`;

  try {
    const res = await fetch(url, { headers });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);
    currentAmlSummary = data;

    const total = Number(data.total_transactions) || 0;
    const alerts = Number(data.total_aml_alerts) || 0;
    const critical = Number(data.critical_risk) || 0;
    const high = Number(data.high_risk) || 0;
    const medium = Number(data.medium_risk) || 0;
    const low = Number(data.low_risk) || 0;

    $('#amlTotalCount') && ($('#amlTotalCount').textContent = formatMonitorCount(total));
    $('#amlTotalAlerts') && ($('#amlTotalAlerts').textContent = formatMonitorCount(alerts));
    $('#amlHighCount') && ($('#amlHighCount').textContent = formatMonitorCount(critical + high));
    $('#amlPendingReview') && ($('#amlPendingReview').textContent = formatMonitorCount(data.aml_open_alerts || 0));
    $('#amlRiskTotal') && ($('#amlRiskTotal').textContent = `Total AML alert: ${formatMonitorCount(alerts)}`);
    $('#amlCriticalCount') && ($('#amlCriticalCount').textContent = `Critical: ${formatMonitorCount(critical)}`);

    renderAmlRiskBars(critical, high, medium, low, Boolean(data.predictions_available));
    renderTrendChart('amlTrendChartWrap', 'amlTrendPeak', data.trend, 'var(--cyan)', Boolean(data.predictions_available));

    updateCombinedOverview();
  } catch(err) {
    console.warn('Failed to load AML dashboard:', err);
    const errorMessage = `Gagal memuat data: ${err.message || String(err)}`;
    renderAmlRiskBars(0, 0, 0, 0, false, errorMessage);
    renderTrendChart('amlTrendChartWrap', 'amlTrendPeak', [], 'var(--cyan)', false, errorMessage);
    const notice = $('#globalDataNotice');
    if (notice && !currentFraudSummary && !currentAmlSummary) {
      notice.innerHTML = `<strong style="color:var(--red)">Peringatan Koneksi FCIP:</strong> Gagal memuat data AML (${escapeHtml(err.message || String(err))}). Periksa status API dan token login.`;
    }
  }

  async function loadAmlModelMetrics() {
    try {
      const result = await API.getModelMetrics();
      if (!result?.ok || !result.metrics) throw new Error(result?.error || 'Metrik model tidak tersedia.');
      renderAmlModelMetricsPanel(result.metrics);
    } catch(err) {
      console.warn('Failed to load AML model metrics:', err);
      renderAmlModelMetricsPanel(null);
    }
  }
}

async function loadAdminDashboardWidgets() {
  try {
    const res = await API.getAdminUsers();
    if (res && res.users) {
      const users = res.users;
      const pending = users.filter(u => u.status === 'pending');
      const body = $('#adminPendingTableBody');
      if (body) {
        if (pending.length === 0) {
          body.innerHTML = '<tr><td colspan="4" style="text-align:center;color:var(--text-muted);padding:14px">Tidak ada permohonan akun tertunda.</td></tr>';
        } else {
          body.innerHTML = pending.map(u => `
            <tr>
              <td><strong>${escapeHtml(u.full_name || u.name)}</strong><br><small style="color:var(--text-muted)">${escapeHtml(u.email)}</small></td>
              <td><span class="tag amber">${escapeHtml((u.requested_role || u.role).toUpperCase())}</span></td>
              <td>${escapeHtml(u.created_at || 'Baru')}</td>
              <td><button class="btn small" onclick="quickApprove('${u.id}', '${u.requested_role || 'analyst'}')">Setujui</button></td>
            </tr>
          `).join('');
        }
      }
    }

    const auditRes = await API.getAuditLogs();
    if (auditRes && auditRes.logs) {
      const logs = auditRes.logs;
      const body = $('#adminRecentAuditBody');
      if (body) {
        body.innerHTML = logs.slice(0, 5).map(l => `
          <tr>
            <td class="nowrap">${escapeHtml(l.created_at || l.time || '—')}</td>
            <td>${escapeHtml(l.user_email || l.actor || 'System')}</td>
            <td>${escapeHtml(l.action || l.event || '—')}</td>
            <td><span class="status closed">${escapeHtml(l.status || 'Success')}</span></td>
          </tr>
        `).join('');
      }

      const auditorBody = $('#auditorLogBody');
      if (auditorBody) {
        auditorBody.innerHTML = logs.slice(0, 8).map(l => `
          <tr>
            <td class="nowrap">${escapeHtml(l.created_at || l.time || '—')}</td>
            <td>${escapeHtml(l.user_email || l.actor || 'System')}</td>
            <td>${escapeHtml(l.action || l.event || '—')}</td>
            <td>${escapeHtml(l.target || l.target_type || '—')}</td>
            <td><span class="status closed">${escapeHtml(l.status || 'Verified')}</span></td>
          </tr>
        `).join('');
      }
    }
  } catch(err) {
    // Silent fail for non-admins
  }
}

let isDashboardInitializing = false;
let dashboardClockTimer = null;

async function updateSidebarCounts() {
  // Now handled globally in global.js
}

// Master Dashboard Initialization
async function initDashboard() {
  if (isDashboardInitializing) return;
  isDashboardInitializing = true;

  try {
    updateUserInfoHeader();
    updateLiveClock();
    if (!dashboardClockTimer) {
      dashboardClockTimer = setInterval(updateLiveClock, 1000);
    }

    // Initialize Dual Dataset Selector
    const dsContext = window.FCIP_DATASET || (typeof FCIP_DATASET !== 'undefined' ? FCIP_DATASET : null);
    let fraudId = null;
    let amlId = null;

    if (dsContext) {
      try {
        await dsContext.init((evt) => {
          if (evt && evt.category === 'FRAUD') {
            loadFraudDashboard(evt.dataset?.upload_id);
          } else if (evt && evt.category === 'AML') {
            loadAmlDashboard(evt.dataset?.upload_id);
          }
        });
        fraudId = dsContext.getActiveFraudUploadId();
        amlId = dsContext.getActiveAmlUploadId();
      } catch (err) {
        console.warn('FCIP_DATASET init error:', err);
      }
    }

    // Load initial Fraud & AML data in parallel
    await Promise.all([
      loadFraudDashboard(fraudId),
      loadAmlDashboard(amlId),
      loadAmlModelMetrics(),
      loadAdminDashboardWidgets()
    ]);
  } finally {
    isDashboardInitializing = false;
  }

  // Listen to independent custom events
  if (!window._fcipDashboardListenersAttached) {
    window._fcipDashboardListenersAttached = true;
    window.addEventListener('fcip:fraud-dataset-changed', (e) => {
      if (e.detail && e.detail.upload_id) {
        loadFraudDashboard(e.detail.upload_id);
      }
    });

    window.addEventListener('fcip:aml-dataset-changed', (e) => {
      if (e.detail && e.detail.upload_id) {
        loadAmlDashboard(e.detail.upload_id);
      }
    });
  }
}

document.addEventListener('DOMContentLoaded', initDashboard);
if (document.readyState === 'complete' || document.readyState === 'interactive') {
  initDashboard();
}

window.onAuthSuccess = function() {
  initDashboard();
};
window.addEventListener('fcip:auth-success', () => {
  initDashboard();
});