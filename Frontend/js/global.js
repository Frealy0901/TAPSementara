/**
 * FCIP Global UI & Shell Script
 * Handles authentication state, role-based navigation, toasts, modals, and user UI.
 */
'use strict';

const $ = (s, root=document) => root.querySelector(s);
const $$ = (s, root=document) => [...root.querySelectorAll(s)];
const idr = n => new Intl.NumberFormat('id-ID',{maximumFractionDigits:0}).format(Number(n)||0);
const rupiah = n => 'Rp ' + idr(n);
const escapeHtml = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

const toast = (message, type='info') => {
  let region = $('#toastRegion');
  if (!region) {
    region = document.createElement('div');
    region.id = 'toastRegion';
    region.className = 'toast-region';
    document.body.appendChild(region);
  }
  const el = document.createElement('div');
  el.className = 'toast ' + (type==='ok'?'ok':type==='err'?'err':'');
  el.textContent = message;
  region.append(el);
  setTimeout(() => el.remove(), 4200);
};

const priorityClass = p => ({Critical:'critical',High:'high',Medium:'medium',Low:'low'}[p]||'medium');
const statusClass = s => ({
  'OPEN':'open','IN PROGRESS':'in-progress','ESCALATED':'escalated','CLOSED':'closed',
  'PENDING REVIEW':'pending','Draft':'pending','Under Review':'in-progress','Approved':'closed',
  'Submitted':'closed','active':'closed','pending':'pending','suspended':'escalated','rejected':'escalated'
}[s]||'open');

// Role configurations (Admin has access to ALL views)
const ROLE_CONFIG = {
  admin: {
    label: 'Administrator',
    badge: 'ROLE: ADMIN',
    badgeClass: 'cyan',
    allowedViews: ['dashboard', 'alerts', 'alert-detail', 'cases', 'rules', 'operations', 'reporting', 'governance'],
  },
  analyst: {
    label: 'AML Analyst',
    badge: 'ROLE: ANALYST',
    badgeClass: 'green',
    allowedViews: ['dashboard', 'alerts', 'alert-detail', 'rules', 'operations'],
  },
  investigator: {
    label: 'AML Investigator',
    badge: 'ROLE: INVESTIGATOR',
    badgeClass: 'blue',
    allowedViews: ['dashboard', 'alerts', 'alert-detail', 'cases', 'reporting'],
  },
  supervisor: {
    label: 'AML Supervisor',
    badge: 'ROLE: SUPERVISOR',
    badgeClass: 'amber',
    allowedViews: ['dashboard', 'alerts', 'alert-detail', 'cases', 'rules', 'reporting'],
  },
  auditor: {
    label: 'Compliance Auditor',
    badge: 'ROLE: AUDITOR (READ-ONLY)',
    badgeClass: 'amber',
    allowedViews: ['dashboard', 'alerts', 'alert-detail', 'cases', 'rules', 'operations', 'reporting', 'governance'],
  },
};

let currentUser = null;
let authToken = null;

function normalizeRoleKey(rawRole) {
  const role = String(rawRole || 'analyst').trim().toLowerCase();
  return ROLE_CONFIG[role] ? role : 'analyst';
}

function getStoredAuth() {
  const token = localStorage.getItem('fcip_token') || sessionStorage.getItem('fcip_token');
  const userJson = localStorage.getItem('fcip_user') || sessionStorage.getItem('fcip_user');
  if (token && userJson) {
    try {
      return { token, user: JSON.parse(userJson) };
    } catch {
      return null;
    }
  }
  return null;
}

function saveAuth(token, user, remember = true) {
  authToken = token;
  currentUser = user;
  document.documentElement.setAttribute('data-fcip-role', normalizeRoleKey(user?.role));
  try {
    localStorage.removeItem('fcip_logged_out');
    sessionStorage.removeItem('fcip_logged_out');
    localStorage.setItem('fcip_token', token);
    localStorage.setItem('fcip_user', JSON.stringify(user));
    sessionStorage.setItem('fcip_token', token);
    sessionStorage.setItem('fcip_user', JSON.stringify(user));
  } catch(e) {}
}

function clearAuth() {
  authToken = null;
  currentUser = null;
  document.documentElement.removeAttribute('data-fcip-role');
  localStorage.removeItem('fcip_token');
  localStorage.removeItem('fcip_user');
  sessionStorage.removeItem('fcip_token');
  sessionStorage.removeItem('fcip_user');
  localStorage.removeItem('fcip_active_fraud_upload_id');
  localStorage.removeItem('fcip_active_aml_upload_id');
  localStorage.removeItem('fcip_last_logged_in_user');
  localStorage.removeItem('fcip_active_upload_id');
  sessionStorage.removeItem('fcip_active_fraud_upload_id');
  sessionStorage.removeItem('fcip_active_aml_upload_id');
  sessionStorage.removeItem('fcip_active_upload_id');
}

function showAuthScreen(box = 'login') {
  document.documentElement.classList.remove('fcip-auth-ready');
  document.documentElement.classList.add('fcip-auth-guest');
  document.documentElement.removeAttribute('data-fcip-role');
  const authShell = $('#authShell');
  const appShell = $('#appShell');
  if (authShell) authShell.style.display = 'flex';
  if (appShell) appShell.style.display = 'none';
  const loginBox = $('#authLoginBox');
  const regBox = $('#authRegisterBox');
  const forgotBox = $('#authForgotBox');
  if (loginBox) loginBox.style.display = box === 'login' ? 'block' : 'none';
  if (regBox) regBox.style.display = box === 'register' ? 'block' : 'none';
  if (forgotBox) forgotBox.style.display = box === 'forgot' ? 'block' : 'none';
}

function hideAuthScreen() {
  document.documentElement.classList.remove('fcip-auth-guest');
  document.documentElement.classList.add('fcip-auth-ready');
  if (currentUser) {
    document.documentElement.setAttribute('data-fcip-role', normalizeRoleKey(currentUser.role));
  }
  const authShell = $('#authShell');
  const appShell = $('#appShell');
  if (authShell) authShell.style.display = 'none';
  if (appShell) appShell.style.display = 'grid';
}

function showAppScreen() {
  hideAuthScreen();
  updateUserUI();
}

function setAuthAlert(msg, type = 'error') {
  const alertEl = $('#authAlert');
  if (!alertEl) return;
  if (!msg) {
    alertEl.style.display = 'none';
    alertEl.textContent = '';
    return;
  }
  alertEl.className = 'auth-alert ' + type;
  alertEl.textContent = msg;
  alertEl.style.display = 'block';
}

function updateUserUI() {
  if (!currentUser) return;
  const role = normalizeRoleKey(currentUser.role);
  const cfg = ROLE_CONFIG[role] || ROLE_CONFIG.analyst;
  document.documentElement.setAttribute('data-fcip-role', role);

  // Sidebar profile
  const userNameEl = $('#sidebarUserName');
  const userRoleEl = $('#sidebarUserRole');
  const avatarEl = $('#sidebarAvatar');
  if (userNameEl) userNameEl.textContent = currentUser.full_name || currentUser.name || cfg.label;
  if (userRoleEl) userRoleEl.textContent = `Role: ${cfg.label}`;
  if (avatarEl) {
    const initials = (currentUser.full_name || currentUser.name || 'FC')
      .split(' ')
      .map(w => w[0])
      .slice(0, 2)
      .join('')
      .toUpperCase();
    avatarEl.textContent = initials;
  }

  // Topbar role badge
  const topRoleBadge = $('#topRoleBadge');
  if (topRoleBadge) {
    topRoleBadge.className = `tag ${cfg.badgeClass}`;
    topRoleBadge.textContent = cfg.badge;
  }

  // Filter sidebar navigation
  const allowed = cfg.allowedViews || [];
  $$('.nav-item').forEach(item => {
    const viewName = item.dataset.view;
    if (viewName) {
      if (allowed.includes(viewName) || role === 'admin') {
        item.style.display = 'flex';
      } else {
        item.style.display = 'none';
      }
    }
  });

  // Auditor Banner
  const auditorBanner = $('#auditorBanner');
  if (auditorBanner) {
    auditorBanner.style.display = role === 'auditor' ? 'block' : 'none';
  }

  // Role dashboard view switching if on dashboard
  if (typeof window.syncRoleDashboardViews === 'function') {
    window.syncRoleDashboardViews(role);
  }
}

// Modal helper
function openModal({ title, description, fields = [], onConfirm }) {
  const backdrop = $('#modalBackdrop');
  if (!backdrop) return;
  const titleEl = $('#modalTitle');
  const descEl = $('#modalDescription');
  const fieldsEl = $('#modalFields');
  const formEl = $('#modalForm');
  if (titleEl) titleEl.textContent = title;
  if (descEl) descEl.textContent = description || '';
  if (fieldsEl) {
    fieldsEl.innerHTML = fields.map(f => `
      <label class="field-label" style="display:block;margin-bottom:12px;font-size:12px">
        <span style="display:block;margin-bottom:4px;color:var(--text-muted)">${escapeHtml(f.label)}</span>
        ${f.type === 'select' ? `
          <select class="field-select" name="${escapeHtml(f.name)}" style="width:100%;padding:8px;background:var(--bg-card);border:1px solid var(--border);border-radius:6px;color:var(--text)">
            ${(f.options || []).map(opt => `<option value="${escapeHtml(opt.value)}">${escapeHtml(opt.label)}</option>`).join('')}
          </select>
        ` : f.type === 'textarea' ? `
          <textarea class="field-input" name="${escapeHtml(f.name)}" rows="3" style="width:100%;padding:8px;background:var(--bg-card);border:1px solid var(--border);border-radius:6px;color:var(--text)">${escapeHtml(f.value || '')}</textarea>
        ` : `
          <input type="${escapeHtml(f.type || 'text')}" class="field-input" name="${escapeHtml(f.name)}" value="${escapeHtml(f.value || '')}" style="width:100%;padding:8px;background:var(--bg-card);border:1px solid var(--border);border-radius:6px;color:var(--text)">
        `}
      </label>
    `).join('');
  }

  backdrop.style.display = 'flex';
  const cancelBtn = $('#cancelModal');
  if (cancelBtn) {
    cancelBtn.onclick = closeModal;
  }
  if (formEl) {
    formEl.onsubmit = (e) => {
      e.preventDefault();
      const formData = new FormData(formEl);
      const data = Object.fromEntries(formData.entries());
      if (typeof onConfirm === 'function') {
        onConfirm(data);
      }
      closeModal();
    };
  }
}

function closeModal() {
  const backdrop = $('#modalBackdrop');
  if (backdrop) backdrop.style.display = 'none';
}

function syncInitialSessionUI() {
  const isLoggedOut = localStorage.getItem('fcip_logged_out') === '1' || sessionStorage.getItem('fcip_logged_out') === '1';
  const auth = getStoredAuth();
  if (auth && !isLoggedOut) {
    currentUser = auth.user;
    authToken = auth.token;
    hideAuthScreen();
    updateUserUI();
    return true;
  }
  clearAuth();
  showAuthScreen('login');
  return false;
}

if ($('#appShell') || $('#authShell')) {
  syncInitialSessionUI();
}

// Global initialization
document.addEventListener('DOMContentLoaded', () => {
  // Mobile menu toggle
  const mobileBtn = $('#mobileMenu');
  const sidebar = $('#sidebar');
  if (mobileBtn && sidebar) {
    mobileBtn.addEventListener('click', () => sidebar.classList.toggle('open'));
  }

  // Logout buttons
  const logoutAction = () => {
    localStorage.setItem('fcip_logged_out', '1');
    sessionStorage.setItem('fcip_logged_out', '1');
    clearAuth();
    toast('Anda telah keluar dari platform.', 'ok');
    showAuthScreen('login');
    if (window.location.pathname !== '/' && window.location.pathname !== '/dashboard') {
      setTimeout(() => {
        window.location.href = '/';
      }, 350);
    }
  };

  const topLogout = $('#topLogoutBtn');
  const sideLogout = $('#sidebarLogoutBtn');
  if (topLogout) topLogout.addEventListener('click', logoutAction);
  if (sideLogout) sideLogout.addEventListener('click', logoutAction);

  // Wire navigation buttons with data-go attribute
  $$('[data-go]').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      const target = btn.dataset.go;
      if (target === 'alert-detail') window.location.href = '/alerts/detail';
      else if (target === 'alerts') window.location.href = '/alerts';
      else if (target === 'cases') window.location.href = '/cases';
      else if (target === 'operations') window.location.href = '/operations';
      else if (target === 'reporting') window.location.href = '/reporting';
      else if (target === 'governance') window.location.href = '/governance';
      else if (target === 'dashboard') window.location.href = '/dashboard';
      else window.location.href = '/' + target;
    });
  });

  // Modal backdrop click & cancel
  const backdrop = $('#modalBackdrop');
  if (backdrop) {
    backdrop.addEventListener('click', e => {
      if (e.target === backdrop) closeModal();
    });
  }
  const cancelModalBtn = $('#cancelModal');
  if (cancelModalBtn) cancelModalBtn.addEventListener('click', closeModal);
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') closeModal();
  });

  // Check stored session
  if (syncInitialSessionUI()) {
    // Update sidebar navigation counts globally on every page load
    updateSidebarNavCounts();
  }

  // Auth login form
  const loginForm = $('#loginForm');
  if (loginForm) {
    loginForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      setAuthAlert('');
      const email = $('#loginEmail')?.value.trim();
      const password = $('#loginPassword')?.value;
      const remember = $('#rememberMe')?.checked ?? true;

      try {
        const res = await API.login(email, password);
        if (res.ok && res.token) {
          saveAuth(res.token, res.user, remember);
          hideAuthScreen();
          updateUserUI();
          toast(`Selamat datang, ${res.user.full_name || res.user.role}!`, 'ok');
          // Update sidebar navigation counts after login
          updateSidebarNavCounts();
          if (typeof window.onAuthSuccess === 'function') {
            window.onAuthSuccess();
          }
          window.dispatchEvent(new CustomEvent('fcip:auth-success', { detail: res.user }));
        } else {
          setAuthAlert(res.error || 'Autentikasi gagal.');
        }
      } catch (err) {
        setAuthAlert(err.error || 'Gagal tersambung ke server.');
      }
    });
  }

  // Quick Demo Pills with instant auto-submit
  $$('.quick-pill').forEach(pill => {
    pill.addEventListener('click', () => {
      const role = pill.dataset.demoRole;
      if (role) {
        const emailInput = $('#loginEmail');
        const passInput = $('#loginPassword');
        if (emailInput) emailInput.value = `${role}@fcip.id`;
        if (passInput) passInput.value = 'Password123!';
        
        const form = $('#loginForm');
        if (form) {
          if (typeof form.requestSubmit === 'function') {
            form.requestSubmit();
          } else {
            form.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
          }
        }
      }
    });
  });

  // Auth box toggles
  const wireClick = (selectors, action) => {
    selectors.forEach(sel => $(sel)?.addEventListener('click', action));
  };
  wireClick(['#toRegisterBtn', '#toRegisterLink'], () => showAuthScreen('register'));
  wireClick(['#toForgotBtn', '#toForgotLink'], () => showAuthScreen('forgot'));
  wireClick(['#toLoginFromReg', '#backToLoginFromReg'], () => showAuthScreen('login'));
  wireClick(['#toLoginFromForgot', '#backToLoginFromForgot'], () => showAuthScreen('login'));

  // Password visibility toggles
  $('#toggleLoginPassword')?.addEventListener('click', () => {
    const inp = $('#loginPassword');
    if (inp) inp.type = inp.type === 'password' ? 'text' : 'password';
  });
  $('#toggleRegPassword')?.addEventListener('click', () => {
    const inp = $('#regPassword');
    if (inp) inp.type = inp.type === 'password' ? 'text' : 'password';
  });

  // Registration Form
  const regForm = $('#registerForm');
  if (regForm) {
    regForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const payload = {
        full_name: $('#regFullName')?.value.trim(),
        email: $('#regEmail')?.value.trim(),
        password: $('#regPassword')?.value,
        requested_role: $('#regRole')?.value
      };
      try {
        const res = await API.register(payload);
        if (res.ok) {
          toast('Pendaftaran berhasil! Akun menunggu persetujuan Administrator.', 'ok');
          showAuthScreen('login');
        } else {
          setAuthAlert(res.error || 'Pendaftaran gagal.');
        }
      } catch (err) {
        setAuthAlert(err.error || 'Gagal tersambung ke server.');
      }
    });
  }
});

window.FCIP_GLOBAL = {
  getStoredAuth,
  saveAuth,
  clearAuth,
  updateUserUI,
  showAuthScreen,
  hideAuthScreen,
  openModal,
  closeModal,
  toast,
  rupiah,
  idr,
  escapeHtml
};

// Global function to update sidebar navigation counts
async function updateSidebarNavCounts() {
  const numberFormat = new Intl.NumberFormat('id-ID');
  const onAlertQueuePage = Boolean($('#view-alerts'));
  const onCaseManagementPage = Boolean($('#view-cases'));

  const updateAlertCount = async () => {
    if (onAlertQueuePage) return;
    try {
      const data = await API.getCriticalAccounts({ priority: 'ALL', page: 0, limit: 1 });
      if (!data?.ok) throw new Error(data?.error || 'Data Alert Queue tidak tersedia.');
      const navAlertCount = $('#navAlertCount');
      if (navAlertCount) navAlertCount.textContent = numberFormat.format(Number(data.total_accounts) || 0);
    } catch (err) {
      console.warn('Failed to update Alert Queue sidebar count:', err);
    }
  };

  const updateCaseCount = async () => {
    if (onCaseManagementPage) return;
    try {
      const data = await API.getCases();
      if (!data?.ok || !Array.isArray(data.cases)) {
        throw new Error(data?.error || 'Data Case Management tidak tersedia.');
      }
      const navCaseCount = $('#navCaseCount');
      if (navCaseCount) navCaseCount.textContent = numberFormat.format(data.cases.length);
    } catch (err) {
      console.warn('Failed to update Case Management sidebar count:', err);
    }
  };

  await Promise.all([updateAlertCount(), updateCaseCount()]);
}

window.updateSidebarNavCounts = updateSidebarNavCounts;
