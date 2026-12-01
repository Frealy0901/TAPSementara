/**
 * FCIP Case Management Workspace
 * Integrated directly with MariaDB `investigations` table and audit logging.
 */
'use strict';

let dbCases = [];
let casePage = 0;
const casePageSize = 10;

function formatRupiah(val) {
  return new Intl.NumberFormat('id-ID', {
    style: 'currency',
    currency: 'IDR',
    maximumFractionDigits: 0
  }).format(Number(val) || 0);
}

async function loadCasesFromApi() {
  const tbody = $('#caseTableBody');
  if (tbody && !dbCases.length) {
    tbody.innerHTML = '<tr><td colspan="12" style="text-align:center;padding:24px;color:var(--cyan)">⏳ Memuat kasus investigasi dari MariaDB...</td></tr>';
  }

  try {
    const token = localStorage.getItem('fcip_token') || sessionStorage.getItem('fcip_token');
    const headers = { 'Accept': 'application/json' };
    if (token) headers['Authorization'] = `Bearer ${token}`;

    const res = await fetch('/api/cases', { headers });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (data && data.ok) {
      dbCases = data.cases || [];
      const stats = data.stats || {};

      // Update KPI Cards
      const elActive = $('#caseStatActive');
      if (elActive) elActive.textContent = stats.active_cases ?? dbCases.filter(c => c.status !== 'CLOSED').length;

      const elHigh = $('#caseStatHighRisk');
      if (elHigh) elHigh.textContent = stats.high_critical_risk ?? dbCases.filter(c => ['CRITICAL', 'HIGH'].includes((c.risk || '').toUpperCase())).length;

      const elSla = $('#caseStatSlaRisk');
      if (elSla) elSla.textContent = stats.sla_at_risk ?? dbCases.filter(c => String(c.sla || '').toLowerCase().includes('overdue')).length;

      const elExp = $('#caseStatExposure');
      if (elExp) elExp.textContent = formatRupiah(stats.total_exposure || dbCases.reduce((acc, c) => acc + (Number(c.exposure) || 0), 0));

    }
  } catch (err) {
    console.warn('Failed to load cases from API:', err);
  }

  renderCases();
}

function getFilteredCases() {
  const q = ($('#caseSearch')?.value || '').trim().toLowerCase();
  const riskFilter = ($('#caseRiskFilter')?.value || '').trim().toUpperCase();
  const statusFilter = ($('#caseStatusFilter')?.value || '').trim().toUpperCase();
  const assigneeFilter = ($('#caseAssigneeFilter')?.value || '').trim().toLowerCase();

  return dbCases.filter(c => {
    const hay = `${c.case_id || ''} ${c.subject || ''} ${c.account_id || ''} ${c.alert_id || ''} ${c.case_type || ''} ${c.notes || ''}`.toLowerCase();
    const matchQ = !q || hay.includes(q);
    const matchRisk = !riskFilter || (c.risk || '').toUpperCase() === riskFilter;
    const matchStatus = !statusFilter || (c.status || '').toUpperCase() === statusFilter;
    const matchAssignee = !assigneeFilter || (c.assignee || '').toLowerCase().includes(assigneeFilter);
    return matchQ && matchRisk && matchStatus && matchAssignee;
  });
}

function renderCases() {
  const tbody = $('#caseTableBody');
  if (!tbody) return;

  const filtered = getFilteredCases();
  const total = filtered.length;
  const navCaseCount = $('#navCaseCount');
  if (navCaseCount) navCaseCount.textContent = new Intl.NumberFormat('id-ID').format(total);
  const start = casePage * casePageSize;
  const pageItems = filtered.slice(start, start + casePageSize);

  if (pageItems.length === 0) {
    tbody.innerHTML = '<tr><td colspan="12" style="text-align:center;padding:24px;color:var(--text-muted)">Tidak ada kasus investigasi yang sesuai dengan kriteria filter.</td></tr>';
  } else {
    tbody.innerHTML = pageItems.map(c => {
      const risk = (c.risk || 'MEDIUM').toUpperCase();
      const status = (c.status || 'OPEN').toUpperCase();
      const score = Number(c.risk_score || (risk === 'CRITICAL' ? 92 : risk === 'HIGH' ? 78 : risk === 'MEDIUM' ? 55 : 30));
      const scoreColor = score >= 80 ? 'var(--red)' : score >= 60 ? 'var(--amber)' : 'var(--green)';

      return `
        <tr>
          <td><input type="checkbox" class="check case-check" data-id="${escapeHtml(c.case_id)}"></td>
          <td><strong style="color:var(--cyan);font-family:monospace">${escapeHtml(c.case_id)}</strong></td>
          <td><span style="font-family:monospace;color:var(--muted);font-size:10px">${escapeHtml(c.alert_id || 'ALR-LINKED')}</span></td>
          <td>
            <strong>${escapeHtml(c.subject || 'Entitas')}</strong><br>
            <small style="color:var(--cyan);font-family:monospace">${escapeHtml(c.account_id || '—')}</small>
          </td>
          <td>${escapeHtml(c.case_type || 'Suspicious Flow')}</td>
          <td><strong style="color:${scoreColor}">${score.toFixed(1)}</strong></td>
          <td><span class="tag ${priorityClass(risk)}">${escapeHtml(risk)}</span></td>
          <td><span class="status ${statusClass(status)}">${escapeHtml(status)}</span></td>
          <td>${escapeHtml(c.assignee || 'Unassigned')}</td>
          <td>
            <small>${escapeHtml(c.updated_at || c.created_at || 'Hari ini')}</small><br>
            <span style="font-size:9px;color:${String(c.sla).includes('overdue') ? 'var(--red)' : 'var(--amber)'}">${escapeHtml(c.sla || '24h left')}</span>
          </td>
          <td><span class="tag gray" style="font-size:9px">${escapeHtml(c.disposition || 'Pending Investigation')}</span></td>
          <td>
            <button class="btn ghost small" onclick="openCaseModal('${escapeHtml(c.case_id)}')">Detail &amp; Update</button>
          </td>
        </tr>
      `;
    }).join('');
  }

  const countText = $('#caseCountText');
  if (countText) {
    countText.textContent = `Menampilkan ${pageItems.length} kasus · ${total} total kasus di MariaDB`;
  }
}

window.openCaseModal = function(caseId) {
  const c = dbCases.find(x => x.case_id === caseId);
  if (!c) return;

  const backdrop = $('#caseEditBackdrop');
  if (!backdrop) return;

  $('#editCaseId') && ($('#editCaseId').value = c.case_id);
  $('#editCaseTitle') && ($('#editCaseTitle').textContent = `Kasus: ${c.case_id} · ${c.subject}`);
  $('#editCaseSubtitle') && ($('#editCaseSubtitle').textContent = `Target: ${c.account_id || 'Akun'} | Eksposur: ${formatRupiah(c.exposure)} | Modus: ${c.case_type}`);
  $('#editCaseStatus') && ($('#editCaseStatus').value = (c.status || 'OPEN').toUpperCase());
  $('#editCaseAssignee') && ($('#editCaseAssignee').value = c.assignee || 'Unassigned');
  $('#editCaseDisposition') && ($('#editCaseDisposition').value = c.disposition || 'Pending Investigation');
  $('#editCaseNotes') && ($('#editCaseNotes').value = c.notes || '');

  backdrop.style.display = 'flex';
};

function closeCaseModal() {
  const backdrop = $('#caseEditBackdrop');
  if (backdrop) backdrop.style.display = 'none';
}

async function handleCaseFormSubmit(e) {
  e.preventDefault();
  const caseId = $('#editCaseId')?.value;
  if (!caseId) return;

  if (typeof FCIP_GLOBAL !== 'undefined' && FCIP_GLOBAL.getStoredAuth()?.user?.role === 'auditor') {
    return toast('Akses dibatasi: Auditor berstatus Read-Only.', 'err');
  }

  const payload = {
    status: $('#editCaseStatus')?.value,
    assignee: $('#editCaseAssignee')?.value,
    disposition: $('#editCaseDisposition')?.value,
    notes: $('#editCaseNotes')?.value
  };

  try {
    const token = localStorage.getItem('fcip_token') || sessionStorage.getItem('fcip_token');
    const headers = { 'Content-Type': 'application/json' };
    if (token) headers['Authorization'] = `Bearer ${token}`;

    const res = await fetch(`/api/cases/${encodeURIComponent(caseId)}/update`, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (data && data.ok) {
      toast(`Kasus ${caseId} berhasil diperbarui di MariaDB!`, 'ok');
      closeCaseModal();
      await loadCasesFromApi();
    } else {
      toast(data.error || 'Gagal memperbarui status kasus.', 'err');
    }
  } catch (err) {
    toast(`Gagal tersambung ke server: ${err.message}`, 'err');
  }
}

function exportCasesCsv() {
  if (!dbCases.length) return toast('Tidak ada data kasus untuk diekspor.', 'err');
  const headers = ['Case ID', 'Alert ID', 'Account ID', 'Subject', 'Case Type', 'Exposure IDR', 'Risk Level', 'Risk Score', 'Status', 'Assignee', 'SLA', 'Disposition', 'Notes', 'Updated At'];
  const rows = dbCases.map(c => [
    c.case_id, c.alert_id || '', c.account_id || '', c.subject || '', c.case_type || '',
    c.exposure || 0, c.risk || '', c.risk_score || '', c.status || '', c.assignee || '',
    c.sla || '', c.disposition || '', (c.notes || '').replace(/[\r\n]+/g, ' '), c.updated_at || c.created_at || ''
  ]);

  let csv = headers.join(',') + '\n';
  rows.forEach(r => {
    csv += r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(',') + '\n';
  });

  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `FCIP_Cases_Export_${new Date().toISOString().slice(0,10)}.csv`;
  a.click();
  URL.revokeObjectURL(url);
  toast('Data kasus berhasil diekspor ke CSV.', 'ok');
}

document.addEventListener('DOMContentLoaded', () => {
  loadCasesFromApi();

  $('#caseSearch')?.addEventListener('input', () => { casePage = 0; renderCases(); });
  $('#caseRiskFilter')?.addEventListener('change', () => { casePage = 0; renderCases(); });
  $('#caseStatusFilter')?.addEventListener('change', () => { casePage = 0; renderCases(); });
  $('#caseAssigneeFilter')?.addEventListener('change', () => { casePage = 0; renderCases(); });

  $('#createCaseBtn')?.addEventListener('click', () => {
    window.location.href = '/alerts';
  });
  $('#exportCasesBtn')?.addEventListener('click', exportCasesCsv);
  $('#editCaseForm')?.addEventListener('submit', handleCaseFormSubmit);
  $('#closeCaseModalBtn')?.addEventListener('click', closeCaseModal);
  $('#cancelCaseModalBtn')?.addEventListener('click', closeCaseModal);
  $('#caseEditBackdrop')?.addEventListener('click', (e) => {
    if (e.target.id === 'caseEditBackdrop') closeCaseModal();
  });

  // Bulk actions
  $('#changeCaseStatusBtn')?.addEventListener('click', () => {
    const checked = Array.from(document.querySelectorAll('.case-check:checked')).map(cb => cb.dataset.id);
    if (!checked.length) return toast('Pilih minimal satu kasus terlebih dahulu.', 'err');
    openCaseModal(checked[0]);
  });

  $('#escalateCasesBtn')?.addEventListener('click', async () => {
    const checked = Array.from(document.querySelectorAll('.case-check:checked')).map(cb => cb.dataset.id);
    if (!checked.length) return toast('Pilih minimal satu kasus untuk eskalasi.', 'err');
    try {
      const token = localStorage.getItem('fcip_token') || sessionStorage.getItem('fcip_token');
      const headers = { 'Content-Type': 'application/json' };
      if (token) headers['Authorization'] = `Bearer ${token}`;
      for (const cid of checked) {
        const res = await fetch(`/api/cases/${encodeURIComponent(cid)}/update`, {
          method: 'POST',
          headers,
          body: JSON.stringify({ status: 'ESCALATED', disposition: 'SAR/STR Filed' })
        });
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);
      }
      toast(`${checked.length} kasus berhasil dieskalasi ke investigasi lanjut.`, 'ok');
      await loadCasesFromApi();
    } catch (err) {
      toast(`Gagal mengeskalasi kasus: ${err.message}`, 'err');
    }
  });
});
