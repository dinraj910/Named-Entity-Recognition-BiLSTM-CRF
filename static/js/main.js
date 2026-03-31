/* ═══════════════════════════════════════════════════════
   NER Web App — Frontend JS
   Author: DINRAJ K DINESH
   ═══════════════════════════════════════════════════════ */

'use strict';

// ── DOM refs ─────────────────────────────────────────────────
const inputText      = document.getElementById('inputText');
const analyseBtn     = document.getElementById('analyseBtn');
const clearBtn       = document.getElementById('clearBtn');
const exampleBtn     = document.getElementById('exampleBtn');
const charCount      = document.getElementById('charCount');
const loadingBar     = document.getElementById('loadingBar');
const resultsSection = document.getElementById('resultsSection');
const errorBox       = document.getElementById('errorBox');
const errorMsg       = document.getElementById('errorMsg');

const annotatedText  = document.getElementById('annotatedText');
const entityCount    = document.getElementById('entityCount');
const entitiesList   = document.getElementById('entitiesList');
const statsBody      = document.getElementById('statsBody');
const tokenTableBody = document.getElementById('tokenTableBody');

// ── State ─────────────────────────────────────────────────────
let examples = [];
let exampleIdx = 0;

// ── Fetch examples on load ─────────────────────────────────────
fetch('/examples')
  .then(r => r.json())
  .then(data => { examples = data; });

// ── Character counter ──────────────────────────────────────────
inputText.addEventListener('input', () => {
  const n = inputText.value.length;
  charCount.textContent = n;
  charCount.style.color = n > 900 ? '#f87171' : '';
});

// ── Clear ──────────────────────────────────────────────────────
clearBtn.addEventListener('click', () => {
  inputText.value = '';
  charCount.textContent = '0';
  hideResults();
  hideError();
  inputText.focus();
});

// ── Example cycling ────────────────────────────────────────────
exampleBtn.addEventListener('click', () => {
  if (!examples.length) return;
  inputText.value = examples[exampleIdx % examples.length];
  charCount.textContent = inputText.value.length;
  exampleIdx++;
  hideResults();
  hideError();
});

// ── Analyse on Enter (Ctrl/Cmd + Enter) ───────────────────────
inputText.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    runAnalysis();
  }
});

// ── Analyse button ────────────────────────────────────────────
analyseBtn.addEventListener('click', runAnalysis);

// ── Core analysis function ────────────────────────────────────
async function runAnalysis() {
  const text = inputText.value.trim();
  if (!text) {
    showError('Please enter a sentence first.');
    return;
  }

  hideResults();
  hideError();
  setLoading(true);

  try {
    const res  = await fetch('/predict', {
      method  : 'POST',
      headers : { 'Content-Type': 'application/json' },
      body    : JSON.stringify({ text }),
    });

    const data = await res.json();

    if (!res.ok) {
      showError(data.error || 'Server error — please try again.');
      return;
    }

    renderResults(data);

  } catch (err) {
    showError('Network error — is the Flask server running?');
  } finally {
    setLoading(false);
  }
}

// ── Render results ────────────────────────────────────────────
function renderResults(data) {
  renderAnnotatedText(data.tokens);
  renderEntitiesList(data.entities);
  renderStats(data.type_counts, data.total);
  renderTokenTable(data.tokens);

  entityCount.textContent =
    data.total === 0 ? 'No entities found'
    : `${data.total} ${data.total === 1 ? 'entity' : 'entities'} found`;

  resultsSection.style.display = 'block';
  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ── Annotated text with coloured spans ────────────────────────
function renderAnnotatedText(tokens) {
  annotatedText.innerHTML = '';

  let html     = '';
  let i        = 0;

  while (i < tokens.length) {
    const { token, tag } = tokens[i];

    if (tag.startsWith('B-')) {
      const etype = tag.slice(2);
      // Collect full entity span
      let span = [token];
      let j    = i + 1;
      while (j < tokens.length && tokens[j].tag === `I-${etype}`) {
        span.push(tokens[j].token);
        j++;
      }
      const entityText = span.join(' ');
      html += `<span class="ent-span ent-${etype}"
                     data-label="${etype}"
                     title="${etype}">${escHtml(entityText)}</span>`;
      // Add space after unless followed immediately by punctuation
      if (j < tokens.length && !isPunct(tokens[j].token)) html += ' ';
      i = j;

    } else {
      html += escHtml(token);
      if (i + 1 < tokens.length && !isPunct(tokens[i + 1].token)) html += ' ';
      i++;
    }
  }

  annotatedText.innerHTML = html;
}

// ── Entities list ─────────────────────────────────────────────
function renderEntitiesList(entities) {
  entitiesList.innerHTML = '';

  if (!entities.length) {
    entitiesList.innerHTML = '<p class="no-entities">No named entities detected in this text.</p>';
    return;
  }

  entities.forEach((ent, idx) => {
    const div = document.createElement('div');
    div.className = 'entity-item';
    div.style.animationDelay = `${idx * 0.05}s`;
    div.innerHTML = `
      <span class="entity-text">${escHtml(ent.text)}</span>
      <span class="tag-chip tag-${ent.label.toLowerCase()}">${ent.label}</span>
    `;
    entitiesList.appendChild(div);
  });
}

// ── Stats bars ────────────────────────────────────────────────
function renderStats(typeCounts, total) {
  statsBody.innerHTML = '';
  const order = ['PER', 'ORG', 'LOC', 'MISC'];
  const max   = Math.max(...Object.values(typeCounts), 1);

  order.forEach(type => {
    const count = typeCounts[type] || 0;
    const pct   = total > 0 ? Math.round((count / max) * 100) : 0;

    const row = document.createElement('div');
    row.className = 'stat-row';
    row.innerHTML = `
      <span class="stat-label">${type}</span>
      <div class="stat-bar-wrap">
        <div class="stat-bar ${type.toLowerCase()}"
             style="width: 0%"
             data-target="${pct}%"></div>
      </div>
      <span class="stat-num">${count}</span>
    `;
    statsBody.appendChild(row);

    // Animate bar width
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        row.querySelector('.stat-bar').style.width = `${pct}%`;
      });
    });
  });
}

// ── Token table ───────────────────────────────────────────────
function renderTokenTable(tokens) {
  tokenTableBody.innerHTML = '';

  tokens.forEach(({ token, tag }, idx) => {
    const etype     = tag === 'O' ? '—' : tag.slice(2);
    const bioClass  = tag === 'O' ? 'bio-o'
                    : tag.startsWith('B-') ? 'bio-b' : 'bio-i';
    const chipClass = etype !== '—'
                    ? `tag-chip tag-${etype.toLowerCase()}`
                    : '';

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="td-idx">${idx + 1}</td>
      <td class="td-token">${escHtml(token)}</td>
      <td class="td-bio"><span class="${bioClass}">${tag}</span></td>
      <td class="td-type">
        ${etype !== '—'
          ? `<span class="${chipClass}">${etype}</span>`
          : `<span style="color:var(--text-muted)">—</span>`}
      </td>
    `;
    tokenTableBody.appendChild(tr);
  });
}

// ── UI helpers ────────────────────────────────────────────────
function setLoading(active) {
  analyseBtn.classList.toggle('loading', active);
  analyseBtn.querySelector('.btn-text').textContent =
    active ? 'Analysing…' : 'Analyse';
  loadingBar.classList.toggle('active', active);
}

function hideResults() {
  resultsSection.style.display = 'none';
}

function showError(msg) {
  errorMsg.textContent = msg;
  errorBox.style.display = 'flex';
}

function hideError() {
  errorBox.style.display = 'none';
}

function escHtml(str) {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function isPunct(token) {
  return /^[.,;:!?)"'\]—–-]/.test(token);
}
