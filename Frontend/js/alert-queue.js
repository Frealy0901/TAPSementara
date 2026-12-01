/**
 * FCIP Alert Queue Management & Triage
 * Displays unique accounts with alert records from Fraud and/or AML.
 */
(function() {
'use strict';

let criticalAccounts = [];
let accountPage = 0;
const accountPageSize = 25;
let totalAccountCount = 0;
let totalPages = 1;
let searchDebounceTimer = null;
let activeCaseContext = null;
let lastLoadError = null;

function formatNumber(n) {
  return new Intl.NumberFormat('id-ID').format(Number(n) || 0);
}

function rupiah(amount) {
  return 'Rp ' + new Intl.NumberFormat('id-ID').format(Number(amount) || 0);
}

function statusClass(status) {
  const s = String(status || '').toUpperCase();
  if (s.includes('CLOSED')) return 'closed';
  if (s.includes('ESCALAT')) return 'escalated';
  if (s.includes('INVESTIGAT') || s.includes('PROGRESS')) return 'in-progress';
  return 'open';
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

async function loadAlertsFromApi() {
  const datasetSelect = $('#alertDatasetSelector');
  const urlParams = new URLSearchParams(window.location.search);
  const explicitUploadId = urlParams.get('upload_id') || '';
  const urlType = (urlParams.get('type') || '').trim().toUpperCase();

  let activeUploadId = '';
  if (datasetSelect && datasetSelect.value) {
    activeUploadId = datasetSelect.value;
  } else if (explicitUploadId) {
    activeUploadId = explicitUploadId;
  } else if (window.FCIP_DATASET && FCIP_DATASET.getActiveUploadId()) {
    activeUploadId = FCIP_DATASET.getActiveUploadId();
  } else {
    activeUploadId = 'ALL';
  }

  // Set type filter if coming from URL
  const typeFilterEl = $('#alertTypeFilter');
  if (typeFilterEl && !typeFilterEl.value && (urlType === 'FRAUD' || urlType === 'AML')) {
    typeFilterEl.value = urlType;
  }
  const activeTypeFilter = (typeFilterEl?.value || '').trim().toUpperCase();

  const queueSource = $('#alertQueueSource');
  if (queueSource) {
    if (activeUploadId && activeUploadId !== 'ALL') {
      const opt = datasetSelect ? datasetSelect.selectedOptions[0] : null;
      const dType = opt ? (opt.getAttribute('data-type') || '') : '';
      queueSource.textContent = `Batch: ${activeUploadId} (${dType || 'ACTIVE'})`;
    } else {
      queueSource.textContent = activeTypeFilter ? `All Datasets · Filter: ${activeTypeFilter}` : 'All Datasets Active';
    }
  }

  const searchVal = ($('#alertSearch')?.value || '').trim();
  const priorityVal = ($('#alertPriorityFilter')?.value || '').trim();
  const statusVal = ($('#alertStatusFilter')?.value || '').trim();
  const assigneeVal = ($('#alertAssigneeFilter')?.value || '').trim();

  const tbody = $('#alertQueueBody') || $('#alertQueueTableBody');
  if (tbody) {
    tbody.innerHTML = `<tr><td colspan="10"><div style="text-align:center;padding:28px;color:var(--text-muted)"><span style="display:inline-block;animation:spin 1s infinite linear">⏳</span> Memuat daftar akun terindikasi dari database...</div></td></tr>`;
  }

  try {
    const params = {
      page: accountPage,
      limit: accountPageSize
    };

    if (activeUploadId && activeUploadId !== 'ALL') {
      params.upload_id = activeUploadId;
    }
    if (activeTypeFilter && activeTypeFilter !== 'ALL') {
      params.type = activeTypeFilter;
    }
    if (priorityVal && priorityVal.toUpperCase() !== 'ALL') {
      params.priority = priorityVal.toUpperCase();
    } else {
      params.priority = 'ALL';
    }
    if (searchVal) {
      params.search = searchVal;
    }
    if (statusVal && statusVal !== 'ALL') {
      params.status = statusVal;
    }
    if (assigneeVal && assigneeVal !== 'ALL' && assigneeVal.toLowerCase() !== 'anyone') {
      params.analyst = assigneeVal;
    }

    lastLoadError = null;
    const res = await API.getCriticalAccounts(params);
    if (res && res.ok && Array.isArray(res.accounts)) {
      criticalAccounts = res.accounts;
      totalAccountCount = Number(res.total_accounts) || 0;
      totalPages = Number(res.total_pages) || 1;
    } else {
      lastLoadError = (res && res.error) || 'Data alert tidak tersedia.';
      criticalAccounts = [];
      totalAccountCount = 0;
      totalPages = 1;
    }
  } catch (err) {
    console.warn('API getCriticalAccounts error:', err);
    lastLoadError = (err && (err.error || err.message)) || 'Gagal terhubung ke API Alert Queue.';
    criticalAccounts = [];
    totalAccountCount = 0;
    totalPages = 1;
  }

  renderAlertQueue();
}

function renderAlertQueue() {
  const tbody = $('#alertQueueBody') || $('#alertQueueTableBody');
  if (!tbody) return;

  if (lastLoadError) {
    tbody.innerHTML = `<tr><td colspan="10"><div class="empty-state" style="text-align:center;padding:36px;color:var(--red)">⚠️ ${escapeHtml(lastLoadError)}</div></td></tr>`;
  } else if (criticalAccounts.length === 0) {
    tbody.innerHTML = '<tr><td colspan="10"><div class="empty-state" style="text-align:center;padding:36px;color:var(--text-muted)">Tidak ada akun dengan alert yang cocok dengan kriteria filter pada dataset ini.</div></td></tr>';
  } else {
    const startIndex = accountPage * accountPageSize;
    tbody.innerHTML = criticalAccounts.map((a, idx) => {
      const rowNo = startIndex + idx + 1;
      const typeStr = (a.alert_type || 'AML').toUpperCase();
      let typeClass = 'aml';
      if (typeStr.includes('FRAUD') && typeStr.includes('AML')) {
        typeClass = 'fraud-aml';
      } else if (typeStr === 'FRAUD') {
        typeClass = 'fraud';
      }

      const scoreVal = Number(a.highest_risk_score) || 0;
      let scoreColor = 'var(--text-secondary)';
      if (scoreVal >= 80) scoreColor = 'var(--red)';
      else if (scoreVal >= 60) scoreColor = 'var(--amber)';
      else if (scoreVal >= 30) scoreColor = 'var(--amber)';

      const prioRaw = String(a.priority || 'MEDIUM').toUpperCase();
      let prioClass = 'medium';
      if (prioRaw.includes('CRIT')) prioClass = 'critical';
      else if (prioRaw.includes('HIGH')) prioClass = 'high';
      else if (prioRaw.includes('LOW')) prioClass = 'low';

      const totalAlerts = Number(a.total_alerts || a.total_critical_alerts) || 1;
      const totalAmt = Number(a.total_amount_idr) || 0;
      const statusText = (a.status || 'OPEN').toUpperCase();
      const analystName = a.analyst || 'Unassigned';

      return `
        <tr>
          <td class="nowrap" style="color:var(--text-muted);font-size:11px">${rowNo}</td>
          <td>
            <a href="javascript:void(0)" 
               class="account-interactive-link acct-id-link" 
               data-account="${escapeHtml(a.account_id)}" 
               data-type="${escapeHtml(typeStr)}" 
               data-batch="${escapeHtml(a.upload_batch_id || '')}" 
               title="Klik untuk membuka Account Detail">
              ${escapeHtml(a.account_id)}
            </a>
          </td>
          <td>
            <strong style="color:var(--text-primary);font-size:12px">${escapeHtml(a.customer_name || '—')}</strong>
          </td>
          <td>
            <span class="type-pill ${typeClass}">${escapeHtml(typeStr)}</span>
          </td>
          <td>
            <span class="priority ${prioClass}">${escapeHtml(prioRaw)}</span>
          </td>
          <td class="nowrap text-right" style="text-align:right">
            <strong style="color:var(--text-primary);font-size:12px">${formatNumber(totalAlerts)}</strong>
          </td>
          <td class="nowrap text-right" style="text-align:right">
            <strong style="color:${scoreColor};font-size:12px">${scoreVal.toFixed(1)}%</strong>
          </td>
          <td class="nowrap text-right" style="text-align:right;color:var(--text-secondary)">
            ${rupiah(totalAmt)}
          </td>
          <td>
            <span class="status ${statusClass(statusText)}">${escapeHtml(statusText)}</span>
          </td>
          <td class="nowrap">
            <span style="color:${analystName === 'Unassigned' ? 'var(--text-muted)' : 'var(--text-primary)'}">
              ${escapeHtml(analystName)}
            </span>
          </td>
        </tr>
      `;
    }).join('');
  }

  // Update text & counters
  const countText = $('#alertCountText');
  if (countText) {
    countText.textContent = `Menampilkan ${criticalAccounts.length} akun pada halaman ini · ${formatNumber(totalAccountCount)} total akun terindikasi`;
  }
  const pagText = $('#alertPaginationText');
  if (pagText) {
    pagText.textContent = `Halaman ${accountPage + 1} dari ${totalPages} · Urutan: Skor Tertinggi, Total Alert, Waktu Terbaru`;
  }

  const prevBtn = $('#alertPrevPage');
  const nextBtn = $('#alertNextPage');
  if (prevBtn) prevBtn.disabled = accountPage === 0;
  if (nextBtn) nextBtn.disabled = (accountPage + 1) >= totalPages;

  const navCount = $('#navAlertCount');
  if (navCount) navCount.textContent = formatNumber(totalAccountCount);
}

function initAlertQueue() {
  const dsContext = window.FCIP_DATASET || (typeof FCIP_DATASET !== 'undefined' ? FCIP_DATASET : null);
  if (dsContext) {
    dsContext.init(() => {
      accountPage = 0;
      loadAlertsFromApi();
    }).then(() => {
      loadAlertsFromApi();
    }).catch(() => {
      loadAlertsFromApi();
    });
  } else {
    loadAlertsFromApi();
  }

  // Search input with debounce
  $('#alertSearch')?.addEventListener('input', () => {
    clearTimeout(searchDebounceTimer);
    searchDebounceTimer = setTimeout(() => {
      accountPage = 0;
      loadAlertsFromApi();
    }, 300);
  });

  // Filter dropdown listeners
  ['#alertPriorityFilter', '#alertAssigneeFilter', '#alertStatusFilter'].forEach(sel => {
    $(sel)?.addEventListener('change', () => {
      accountPage = 0;
      loadAlertsFromApi();
    });
  });

  $('#alertTypeFilter')?.addEventListener('change', () => {
    accountPage = 0;
    loadAlertsFromApi();
  });

  window.addEventListener('fcip:alert-dataset-changed', () => {
    accountPage = 0;
    loadAlertsFromApi();
  });

  // Reset filters button
  $('#resetAlertFilters')?.addEventListener('click', () => {
    const searchInp = $('#alertSearch');
    if (searchInp) searchInp.value = '';
    const prioF = $('#alertPriorityFilter');
    if (prioF) prioF.value = '';
    const assigneeF = $('#alertAssigneeFilter');
    if (assigneeF) assigneeF.value = '';
    const statusF = $('#alertStatusFilter');
    if (statusF) statusF.value = '';
    const typeF = $('#alertTypeFilter');
    if (typeF) typeF.value = '';
    const dsSelect = $('#alertDatasetSelector');
    if (dsSelect) {
      dsSelect.value = 'ALL';
      dsSelect.dispatchEvent(new Event('change'));
    }
    accountPage = 0;
    loadAlertsFromApi();
    if (typeof toast === 'function') toast('Filter alert berhasil direset.', 'info');
  });

  // Pagination buttons
  $('#alertPrevPage')?.addEventListener('click', () => {
    if (accountPage > 0) {
      accountPage--;
      loadAlertsFromApi();
    }
  });
  $('#alertNextPage')?.addEventListener('click', () => {
    if ((accountPage + 1) < totalPages) {
      accountPage++;
      loadAlertsFromApi();
    }
  });

  // Export CSV button
  $('#exportAlertsBtn')?.addEventListener('click', () => {
    if (!criticalAccounts.length) {
      if (typeof toast === 'function') toast('Tidak ada data akun untuk diekspor.', 'err');
      return;
    }
    const headers = ['No', 'Account ID', 'Customer', 'Alert Type', 'Priority', 'Total Critical Alerts', 'Highest Risk Score', 'Total Transaction Amount', 'Status', 'Analyst'];
    const rows = criticalAccounts.map((a, i) => [
      i + 1,
      a.account_id,
      `"${(a.customer_name || '').replace(/"/g, '""')}"`,
      a.alert_type,
      'CRITICAL',
      a.total_critical_alerts,
      a.highest_risk_score,
      a.total_amount_idr,
      a.status,
      `"${(a.analyst || 'Unassigned').replace(/"/g, '""')}"`
    ]);
    const csvContent = 'data:text/csv;charset=utf-8,' + [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `FCIP_Critical_Accounts_${new Date().toISOString().slice(0, 10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  });

  // Account Interactive Detail Modal triggers & listeners
  document.addEventListener('click', (e) => {
    const acctLink = e.target.closest('.account-interactive-link');
    if (acctLink) {
      e.preventDefault();
      const acct = acctLink.getAttribute('data-account');
      const type = acctLink.getAttribute('data-type');
      const batch = acctLink.getAttribute('data-batch');
      openAccountDetailModal(acct, type, batch);
    }
  });

  $('#closeAccountModalBtn')?.addEventListener('click', closeAccountDetailModal);
  $('#closeAccountModalFooterBtn')?.addEventListener('click', closeAccountDetailModal);
  $('#createCaseFromAlertBtn')?.addEventListener('click', createCaseFromAlert);
  $('#accountDetailBackdrop')?.addEventListener('click', (e) => {
    if (e.target.id === 'accountDetailBackdrop') closeAccountDetailModal();
  });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initAlertQueue);
} else {
  initAlertQueue();
}

// =====================================================================
// ACCOUNT INTERACTIVE DETAIL MODAL LOGIC (SECTIONS A, B, C, D, E)
// =====================================================================
async function openAccountDetailModal(accountId, alertType, uploadBatchId) {
  const backdrop = $('#accountDetailBackdrop');
  if (!backdrop) return;

  activeCaseContext = {
    account_id: accountId,
    alert_type: alertType,
    upload_id: uploadBatchId || ''
  };
  const createCaseBtn = $('#createCaseFromAlertBtn');
  if (createCaseBtn) {
    createCaseBtn.disabled = false;
    createCaseBtn.textContent = 'Buat Kasus';
  }

  const isFraud = String(alertType).toUpperCase().includes('FRAUD');
  const isBoth = String(alertType).toUpperCase().includes('FRAUD') && String(alertType).toUpperCase().includes('AML');

  const titleEl = $('#acctModalTitle');
  if (titleEl) titleEl.textContent = `Account Detail: ${accountId}`;
  const iconEl = $('#acctModalIcon');
  if (iconEl) iconEl.textContent = isBoth ? 'FRAUD & AML' : isFraud ? 'FRAUD' : 'AML';
  const typeTag = $('#acctModalTypeTag');
  if (typeTag) {
    typeTag.textContent = isBoth ? 'Fraud & AML Engines' : isFraud ? 'Fraud Engine' : 'AML Engine';
    typeTag.className = `tag ${isBoth ? 'purple' : isFraud ? 'red' : 'cyan'}`;
  }

  backdrop.style.display = 'flex';
  const loadingEl = $('#acctModalLoading');
  const contentEl = $('#acctModalContent');
  if (loadingEl) loadingEl.style.display = 'block';
  if (contentEl) contentEl.style.display = 'none';

  try {
    const token = localStorage.getItem('fcip_token') || sessionStorage.getItem('fcip_token');
    const headers = { 'Accept': 'application/json' };
    if (token) headers['Authorization'] = `Bearer ${token}`;

    let url = `/api/accounts/${encodeURIComponent(accountId)}/detail?type=${encodeURIComponent(alertType || '')}`;
    if (uploadBatchId && uploadBatchId !== 'ALL') {
      url += `&upload_id=${encodeURIComponent(uploadBatchId)}`;
    }

    const res = await fetch(url, { headers });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Failed to fetch account detail');

    const acct = data.account || {};
    const pattern = data.pattern_analysis || {};
    const recommendations = data.recommendations || [];
    const riskMgmt = data.risk_management || {};
    const txList = data.related_transactions || [];

    // SECTION A: SUMMARY
    $('#acctSummaryName') && ($('#acctSummaryName').textContent = acct.customer_name || '—');
    $('#acctSummaryType') && ($('#acctSummaryType').textContent = acct.account_type || 'Tabungan / Wallet');
    $('#acctSummaryStatus') && ($('#acctSummaryStatus').textContent = `${acct.currency || 'IDR'} · ${acct.status || 'Active'}`);
    $('#acctSummaryAlerts') && ($('#acctSummaryAlerts').textContent = `${acct.total_alerts || 0} alerts`);
    $('#acctSummaryTxCount') && ($('#acctSummaryTxCount').textContent = `${formatNumber(acct.total_transactions || 0)} tx`);
    $('#acctSummaryTotalAmount') && ($('#acctSummaryTotalAmount').textContent = rupiah(acct.total_amount || 0));
    $('#acctSummarySuspAmount') && ($('#acctSummarySuspAmount').textContent = rupiah(acct.total_suspicious_amount || 0));
    $('#acctSummaryRiskScore') && ($('#acctSummaryRiskScore').textContent = `${(Number(acct.risk_score) || 0).toFixed(1)} (${acct.risk_level || 'LOW'})`);

    const riskPill = $('#acctRiskPill');
    if (riskPill) {
      riskPill.textContent = `RISK: ${acct.risk_level || 'LOW'} (${(Number(acct.risk_score) || 0).toFixed(1)})`;
      riskPill.className = `tag ${acct.risk_level === 'CRITICAL' || acct.risk_level === 'HIGH' ? 'red' : acct.risk_level === 'MEDIUM' ? 'amber' : 'green'}`;
    }

    // SECTION B: TRANSACTION PATTERN BAR CHART
    const chartWrap = $('#acctPatternChartWrap');
    if (chartWrap) {
      const periods = pattern.periods || [];
      const maxVal = Math.max(1, ...periods.map(p => Math.max(p.in_amount || 0, p.out_amount || 0)));

      chartWrap.innerHTML = periods.map(p => {
        const inH = Math.max(8, Math.round(((p.in_amount || 0) / maxVal) * 110));
        const outH = Math.max(8, Math.round(((p.out_amount || 0) / maxVal) * 110));
        return `
          <div style="display:flex;flex-direction:column;align-items:center;gap:4px;height:100%;justify-content:flex-end">
            <div style="display:flex;align-items:flex-end;gap:4px">
              <div title="Masuk: ${rupiah(p.in_amount)}" style="width:18px;height:${inH}px;background:var(--accent-soft);border-radius:4px 4px 0 0;transition:height 0.3s"></div>
              <div title="Keluar: ${rupiah(p.out_amount)}" style="width:18px;height:${outH}px;background:var(--red);border-radius:4px 4px 0 0;transition:height 0.3s"></div>
            </div>
            <span style="font-size:9px;color:var(--muted);white-space:nowrap">${escapeHtml(p.period)}</span>
          </div>
        `;
      }).join('');
    }

    // Normal vs Suspicious Composition
    const normSuspMeter = $('#acctNormalSuspMeter');
    if (normSuspMeter) {
      const normCnt = pattern.normal_count || 0;
      const suspCnt = pattern.suspicious_count || 0;
      const totalCnt = Math.max(1, normCnt + suspCnt);
      normSuspMeter.innerHTML = `
        <div style="display:flex;justify-content:space-between"><span>Normal:</span><strong>${normCnt} tx (${((normCnt/totalCnt)*100).toFixed(1)}%)</strong></div>
        <div style="height:6px;background:var(--bg-secondary);border-radius:4px;overflow:hidden"><div style="height:100%;width:${(normCnt/totalCnt)*100}%;background:var(--green)"></div></div>
        <div style="display:flex;justify-content:space-between;margin-top:4px"><span style="color:var(--red)">Suspicious:</span><strong style="color:var(--red)">${suspCnt} tx (${((suspCnt/totalCnt)*100).toFixed(1)}%)</strong></div>
        <div style="height:6px;background:var(--bg-secondary);border-radius:4px;overflow:hidden"><div style="height:100%;width:${(suspCnt/totalCnt)*100}%;background:var(--red)"></div></div>
      `;
    }

    // Channels list
    const chanEl = $('#acctChannelsList');
    if (chanEl) {
      const channels = pattern.channels || {};
      const chKeys = Object.keys(channels);
      if (chKeys.length) {
        chanEl.innerHTML = chKeys.map(ch => `<span class="tag gray" style="font-size:9px">${escapeHtml(ch)} (${channels[ch]})</span>`).join('');
      } else {
        chanEl.innerHTML = '<span class="tag gray" style="font-size:9px">ONLINE (100%)</span>';
      }
    }

    // SECTION C: RECOMMENDATIONS & ANOMALY ALERTS
    const recList = $('#acctRecommendationsList');
    if (recList) {
      if (recommendations.length) {
        recList.innerHTML = recommendations.map(r => `
          <div style="background:var(--bg-secondary);border-left:3px solid ${r.type==='CRITICAL'?'var(--red)':r.type==='WARNING'?'var(--amber)':'var(--accent)'};padding:10px 12px;border-radius:2px">
            <strong style="color:var(--text-primary);font-size:11px">${escapeHtml(r.title)}</strong>
            <p style="margin:4px 0 0;font-size:11px;color:var(--text-secondary)">${escapeHtml(r.action)}</p>
            ${r.warning ? `<small style="display:block;margin-top:4px;font-size:10px;color:${r.type==='CRITICAL'?'var(--red)':'var(--amber)'}">[Perhatian] ${escapeHtml(r.warning)}</small>` : ''}
          </div>
        `).join('');
      } else {
        recList.innerHTML = '<div style="color:var(--muted);font-size:10px">Belum ada rekomendasi khusus untuk akun ini.</div>';
      }
    }

    // SECTION D: RISK MANAGEMENT
    const riskBody = $('#acctRiskMgmtBody');
    if (riskBody) {
      const drivers = riskMgmt.risk_drivers || [];
      riskBody.innerHTML = `
        <div style="display:flex;justify-content:space-between;border-bottom:1px solid var(--border);padding-bottom:6px">
          <span style="color:var(--text-muted)">Status Penanganan:</span>
          <span class="status ${statusClass(riskMgmt.handling_status || 'Under Review')}">${escapeHtml(riskMgmt.handling_status || 'Under Review')}</span>
        </div>
        <div style="display:flex;justify-content:space-between;border-bottom:1px solid var(--border);padding-bottom:6px">
          <span style="color:var(--text-muted)">Prioritas Tindak Lanjut:</span>
          <strong style="color:var(--amber)">${escapeHtml(riskMgmt.priority || 'P1 - Critical')}</strong>
        </div>
        <div style="border-bottom:1px solid var(--border);padding-bottom:6px">
          <span style="color:var(--text-muted)">Faktor Risiko Utama (Drivers):</span>
          <ul style="margin:4px 0 0;padding-left:16px;color:var(--text-primary)">
            ${drivers.map(d => `<li style="margin-bottom:2px">${escapeHtml(d)}</li>`).join('')}
          </ul>
        </div>
        <div>
          <span style="color:var(--text-muted)">Langkah Investigasi Berikutnya:</span>
          <div style="margin-top:3px;font-weight:600;color:var(--accent)">${escapeHtml(riskMgmt.next_action || 'Eskalasi ke Analis Senior')}</div>
        </div>
      `;
    }

    // SECTION E: RELATED TRANSACTIONS TABLE
    const txBody = $('#acctRelatedTxBody');
    if (txBody) {
      if (txList.length) {
        txBody.innerHTML = txList.map(t => `
          <tr style="border-bottom:1px solid var(--border-subtle)">
            <td style="padding:6px 8px;font-family:monospace;color:var(--cyan)">${escapeHtml(t.transaction_id || '—')}</td>
            <td style="padding:6px 8px;color:var(--muted)">${escapeHtml(t.value_datetime_utc || '—')}</td>
            <td style="padding:6px 8px;text-align:center">
              <span class="tag ${t.direction === 'IN' ? 'cyan' : 'red'}" style="font-size:9px;padding:1px 5px">${escapeHtml(t.direction || '—')}</span>
            </td>
            <td style="padding:6px 8px;text-align:right;font-weight:600">${rupiah(t.amount_idr || 0)}</td>
            <td style="padding:6px 8px;color:var(--muted)">${escapeHtml(t.channel || 'ONLINE')}</td>
            <td style="padding:6px 8px">${escapeHtml(t.transaction_type || t.synthetic_pattern || 'Transfer')}</td>
            <td style="padding:6px 8px;text-align:center">
              <span class="tag ${t.prediction === 'SUSPICIOUS' ? 'red' : 'green'}" style="font-size:9px;padding:1px 5px">${escapeHtml(t.prediction || 'NORMAL')}</span>
            </td>
            <td style="padding:6px 8px;text-align:center;font-weight:700;color:${Number(t.risk_score)>=70?'var(--red)':Number(t.risk_score)>=40?'var(--amber)':'var(--green)'}">${Number(t.risk_score || 0).toFixed(0)}</td>
            <td style="padding:6px 8px;text-align:center">
              <span class="status ${statusClass(t.status_from_source || 'COMPLETED')}" style="font-size:9px">${escapeHtml(t.status_from_source || 'COMPLETED')}</span>
            </td>
          </tr>
        `).join('');
      } else {
        txBody.innerHTML = '<tr><td colspan="9" style="text-align:center;padding:16px;color:var(--muted)">Belum ada riwayat transaksi pada batch ini.</td></tr>';
      }
    }

    if (loadingEl) loadingEl.style.display = 'none';
    if (contentEl) contentEl.style.display = 'flex';
  } catch(err) {
    console.error('Failed to load account interactive detail:', err);
    if (loadingEl) {
      loadingEl.innerHTML = `<div style="color:var(--red);padding:20px">⚠️ Gagal memuat data akun: ${escapeHtml(err.message || String(err))}</div>`;
    }
  }
}

async function createCaseFromAlert() {
  const button = $('#createCaseFromAlertBtn');
  if (!activeCaseContext || !button) return;

  button.disabled = true;
  try {
    const result = await API.postJson('/api/cases', activeCaseContext);
    button.textContent = 'Kasus Dibuat';
    if (typeof toast === 'function') {
      toast(`Kasus ${result.case_id} berhasil dibuat dan ditautkan ke alert ${result.alert_id}.`, 'ok');
    }
  } catch (err) {
    button.disabled = false;
    if (typeof toast === 'function') {
      toast(err?.error || err?.message || 'Gagal membuat kasus dari alert.', 'err');
    }
  }
}

function closeAccountDetailModal() {
  const backdrop = $('#accountDetailBackdrop');
  if (backdrop) backdrop.style.display = 'none';
  activeCaseContext = null;
}

window.openAccountDetailModal = openAccountDetailModal;
window.closeAccountDetailModal = closeAccountDetailModal;
window.loadAlertsFromApi = loadAlertsFromApi;

window.onAuthSuccess = function() {
  loadAlertsFromApi();
};
window.addEventListener('fcip:auth-success', () => {
  loadAlertsFromApi();
});

})();

