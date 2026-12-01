/**
 * FCIP Comprehensive Reporting Script
 * Connects sections A, B, C, D, E with real data from MariaDB via /api/reporting/stats & /api/reporting/export.
 */
'use strict';

let currentReportingScope = null;
const REPORT_SCOPE_LABELS = {
  type: { all: 'Comprehensive', fraud: 'Fraud', aml: 'AML', cases: 'Cases' },
  risk: { all: 'all risk levels', critical: 'Critical (≥80%)', high: 'High (60–79%)', medium: 'Medium (30–59%)', low: 'Low (<30%)' },
  window: { all: 'all history', '30d': 'last 30 days', '7d': 'last 7 days', current_batch: 'current batch' }
};

function formatRupiah(val) {
  return new Intl.NumberFormat('id-ID', {
    style: 'currency',
    currency: 'IDR',
    maximumFractionDigits: 0
  }).format(Number(val) || 0);
}

function formatNum(n) {
  return new Intl.NumberFormat('id-ID').format(Number(n) || 0);
}

function getReportingScope() {
  return {
    type: $('#reportTypeFilter')?.value || 'all',
    risk: $('#reportRiskFilter')?.value || 'all',
    window: $('#reportDateFilter')?.value || 'all'
  };
}

async function loadReportingStats({ notify = false } = {}) {
  try {
    const scope = getReportingScope();
    const query = new URLSearchParams(scope);
    const token = localStorage.getItem('fcip_token') || sessionStorage.getItem('fcip_token');
    const headers = { 'Accept': 'application/json' };
    if (token) headers['Authorization'] = `Bearer ${token}`;

    const res = await fetch(`/api/reporting/stats?${query}`, { headers });
    const data = await res.json().catch(() => ({}));

    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (!data || !data.ok) throw new Error(data?.error || 'Respons analitik tidak valid.');
    renderAllReports(data);
    currentReportingScope = scope;
    if (notify && typeof toast === 'function') toast('Metrik laporan berhasil diperbarui.', 'ok');
    return true;
  } catch (err) {
    console.warn('Failed to load reporting stats:', err);
    if (typeof toast === 'function') {
      toast(`Gagal memuat analitik pelaporan: ${err.message}`, 'err');
    }
    return false;
  }
}

function renderAllReports(data) {
  const exec = data.executive || {};
  const fraud = data.fraud || {};
  const aml = data.aml || {};
  const inv = data.investigation || {};

  const scopeStatus = $('#reportScopeStatus');
  if (scopeStatus) {
    const scope = data.scope || getReportingScope();
    scopeStatus.textContent = `Cakupan aktif: ${REPORT_SCOPE_LABELS.type[scope.type] || scope.type} · ${REPORT_SCOPE_LABELS.risk[scope.risk] || scope.risk} · ${REPORT_SCOPE_LABELS.window[scope.window] || scope.window}${scope.window === 'current_batch' && scope.batch_id ? ` (${scope.batch_id})` : ''}`;
  }

  // ==========================================
  // BAGIAN A: EXECUTIVE SUMMARY
  // ==========================================
  $('#execTotalTx') && ($('#execTotalTx').textContent = `${formatNum(exec.total_transactions)} tx`);
  $('#execTotalAlerts') && ($('#execTotalAlerts').textContent = formatNum(exec.total_alerts || 0));
  $('#execAlertRatio') && ($('#execAlertRatio').textContent = `${exec.alert_ratio || 0}%`);
  $('#execTotalExposure') && ($('#execTotalExposure').textContent = formatRupiah(exec.total_risk_exposure || 0));
  $('#execActiveCases') && ($('#execActiveCases').textContent = formatNum(exec.active_cases || 0));
  $('#execTotalCases') && ($('#execTotalCases').textContent = `${formatNum(exec.total_cases || 0)} kasus`);
  $('#execSlaCompliance') && ($('#execSlaCompliance').textContent = inv.sla_compliance_rate || 'N/A');

  // ==========================================
  // BAGIAN B: FRAUD REPORT
  // ==========================================
  $('#fraudReportTotal') && ($('#fraudReportTotal').textContent = formatNum(fraud.total_alerts || 0));
  $('#fraudReportOpen') && ($('#fraudReportOpen').textContent = formatNum(fraud.open_alerts || 0));

  const fraudPatternsList = $('#fraudPatternsReportList');
  if (fraudPatternsList) {
    const patterns = fraud.patterns || [];
    const maxCnt = Math.max(1, ...patterns.map(p => p.count || 0));
    fraudPatternsList.innerHTML = patterns.length ? patterns.map(p => `
      <div>
        <div style="display:flex;justify-content:space-between;font-size:10px;margin-bottom:3px">
          <span style="color:var(--text)">${escapeHtml(p.pattern || 'Pattern')}</span>
          <strong>${formatNum(p.count || 0)} alert</strong>
        </div>
        <div style="height:6px;background:var(--bg-secondary);border-radius:4px;overflow:hidden">
          <div style="height:100%;width:${((p.count || 0) / maxCnt) * 100}%;background:var(--red);border-radius:4px"></div>
        </div>
      </div>
    `).join('') : '<p class="muted" style="font-size:11px">Tidak ada alert Fraud dalam cakupan ini.</p>';
  }

  const fraudAccountsBody = $('#fraudTopAccountsBody');
  if (fraudAccountsBody) {
    const accounts = fraud.top_accounts || [];
    if (accounts.length) {
      fraudAccountsBody.innerHTML = accounts.map(a => `
        <tr style="border-bottom:1px solid var(--border-subtle)">
          <td style="font-family:monospace;color:var(--cyan);font-weight:600">${escapeHtml(a.account_id)}</td>
          <td><strong style="color:var(--red)">${a.alert_count} alert</strong></td>
          <td>${formatRupiah(a.total_amount)}</td>
          <td><span class="tag red" style="font-size:9px">${Number(a.max_risk ?? 0).toFixed(0)}</span></td>
        </tr>
      `).join('');
    } else {
      fraudAccountsBody.innerHTML = '<tr><td colspan="4" style="text-align:center;padding:12px;color:var(--muted)">Belum ada data akun berisiko tinggi.</td></tr>';
    }
  }

  // ==========================================
  // BAGIAN C: AML REPORT
  // ==========================================
  $('#amlReportTotal') && ($('#amlReportTotal').textContent = formatNum(aml.total_alerts || 0));
  $('#amlReportStrReady') && ($('#amlReportStrReady').textContent = `${formatNum(aml.cases_with_str_sar_disposition || 0)} Kasus`);

  const amlBars = $('#amlTiersReportBars');
  if (amlBars) {
    const tiers = aml.tiers || {};
    const items = [
      ['Critical Risk (≥ 80%)', Number(tiers.critical) || 0, 'var(--red)'],
      ['High Risk (60% – 79%)', Number(tiers.high) || 0, 'var(--amber)'],
      ['Medium Risk (30% – 59%)', Number(tiers.medium) || 0, 'var(--amber)'],
      ['Low Risk (< 30%)', Number(tiers.low) || 0, 'var(--green)']
    ];
    const maxTier = Math.max(1, ...items.map(x => x[1]));
    amlBars.innerHTML = items.map(([label, val, color]) => `
      <div>
        <div style="display:flex;justify-content:space-between;font-size:10px;margin-bottom:3px">
          <span style="color:var(--muted)">${label}</span>
          <strong>${formatNum(val)} alert</strong>
        </div>
        <div style="height:6px;background:var(--bg-secondary);border-radius:4px;overflow:hidden">
          <div style="height:100%;width:${(val / maxTier) * 100}%;background:${color};border-radius:4px"></div>
        </div>
      </div>
    `).join('');
  }

  const amlTypologies = $('#amlTypologiesReportList');
  if (amlTypologies) {
    const typologies = aml.typologies || [];
    amlTypologies.innerHTML = typologies.length
      ? typologies.map(item => `<div class="sla-item"><div class="sla-label"><span>${escapeHtml(item.pattern || 'UNSPECIFIED')}</span><strong>${formatNum(item.count || 0)} alert</strong></div></div>`).join('')
      : '<p class="muted" style="font-size:11px">Tidak ada data typology AML dalam cakupan ini.</p>';
  }

  // ==========================================
  // BAGIAN D: INVESTIGATION REPORT
  // ==========================================
  $('#invReportTotalCases') && ($('#invReportTotalCases').textContent = formatNum(inv.total_cases || 0));
  $('#invReportActiveCases') && ($('#invReportActiveCases').textContent = formatNum(inv.active_cases || 0));
  $('#invReportClosedCases') && ($('#invReportClosedCases').textContent = formatNum(inv.closed_cases || 0));
  $('#invReportSlaRate') && ($('#invReportSlaRate').textContent = inv.sla_compliance_rate || 'N/A');
}

async function handleExportCsv() {
  const scope = getReportingScope();
  if (!currentReportingScope || Object.keys(scope).some(key => currentReportingScope[key] !== scope[key])) {
    const refreshed = await loadReportingStats();
    if (!refreshed) return;
  }

  const query = new URLSearchParams(scope);
  const token = localStorage.getItem('fcip_token') || sessionStorage.getItem('fcip_token');
  const headers = { 'Accept': 'text/csv' };
  if (token) headers['Authorization'] = `Bearer ${token}`;

  try {
    const res = await fetch(`/api/reporting/export?${query}`, { headers });
    if (!res.ok) {
      const error = await res.json().catch(() => ({}));
      throw new Error(error.error || `HTTP ${res.status}`);
    }

    const blob = await res.blob();
    const contentDisposition = res.headers.get('Content-Disposition') || '';
    const filenameMatch = contentDisposition.match(/filename="?([^";]+)"?/i);
    const filename = filenameMatch?.[1] || `fcip_${scope.type}_report.csv`;
    const objectUrl = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = objectUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    if (typeof toast === 'function') toast('Laporan CSV berhasil diunduh.', 'ok');
  } catch (err) {
    console.error('Failed to export report:', err);
    if (typeof toast === 'function') toast(`Gagal mengekspor laporan: ${err.message}`, 'err');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  loadReportingStats();

  $('#exportReportsBtn')?.addEventListener('click', handleExportCsv);
  $('#refreshReportingBtn')?.addEventListener('click', () => loadReportingStats({ notify: true }));
  $('#applyReportFilterBtn')?.addEventListener('click', () => loadReportingStats({ notify: true }));
});
