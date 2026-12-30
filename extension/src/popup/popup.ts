import type {
  ExtensionResponse,
  RiskTier,
  RuntimeStatus,
  ScoreResult,
} from '../types';

function tierLabel(tier: RiskTier): string {
  switch (tier) {
    case 'high':
      return 'High';
    case 'medium':
      return 'Medium';
    default:
      return 'Low';
  }
}

function backendLabel(backend: RuntimeStatus['backend']): string {
  switch (backend) {
    case 'webgpu':
      return 'WebGPU';
    case 'wasm':
      return 'WASM';
    default:
      return 'Heuristic';
  }
}

function renderScoreResult(container: HTMLElement, result: ScoreResult): void {
  container.textContent = '';

  if (result.jobMeta?.title) {
    const heading = document.createElement('div');
    heading.className = 'job-heading';
    heading.textContent = result.jobMeta.title;
    container.appendChild(heading);

    const sub = document.createElement('div');
    sub.className = 'job-sub';
    const parts = [result.jobMeta.company, result.jobMeta.platform.toUpperCase()].filter(Boolean);
    sub.textContent = parts.join(' • ');
    container.appendChild(sub);
  }

  const grid = document.createElement('div');
  grid.className = 'score-grid';

  for (const [label, score, tier] of [
    ['Ghost Risk', result.ghostScore, result.ghostTier],
    ['Scam Risk', result.scamScore, result.scamTier],
  ] as const) {
    const card = document.createElement('div');
    card.className = `score-card ${tier}`;

    const lbl = document.createElement('div');
    lbl.className = 'score-label';
    lbl.textContent = label;

    const row = document.createElement('div');
    row.className = 'score-row';
    const val = document.createElement('span');
    val.className = 'score-value';
    val.textContent = `${Math.round(score * 100)}%`;
    const tierEl = document.createElement('span');
    tierEl.className = 'score-tier';
    tierEl.textContent = tierLabel(tier);
    row.append(val, tierEl);

    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.width = `${Math.max(3, Math.round(score * 100))}%`;
    track.appendChild(fill);

    card.append(lbl, row, track);
    grid.appendChild(card);
  }
  container.appendChild(grid);

  const meta = document.createElement('div');
  meta.className = 'meta-line';
  const left = document.createElement('span');
  left.textContent = `${backendLabel(result.backend)} • ${
    result.cacheHit ? 'Cache hit' : `${Math.round(result.latencyMs)} ms`
  }`;
  const right = document.createElement('span');
  right.textContent = result.atsVerification
    ? `ATS: ${result.atsVerification.status}`
    : `Model v${result.modelVersion}`;
  meta.append(left, right);
  container.appendChild(meta);

  if (result.notice || result.isPlaceholderModel || result.modelMode === 'heuristic_fallback') {
    const notice = document.createElement('div');
    notice.className = 'notice';
    notice.textContent =
      result.notice ?? 'Placeholder fallback scorer active — awaiting trained ONNX model.';
    container.appendChild(notice);
  }

  if (result.reasons.length > 0) {
    const reasonsWrap = document.createElement('div');
    reasonsWrap.className = 'reasons';
    for (const reason of result.reasons) {
      const item = document.createElement('div');
      item.className = 'reason';

      const arrow = document.createElement('span');
      const up = reason.direction === 'increases_risk';
      arrow.className = up ? 'arrow-up' : 'arrow-down';
      arrow.textContent = up ? '▲' : '▼';

      const copy = document.createElement('div');
      const rLabel = document.createElement('div');
      rLabel.className = 'reason-label';
      rLabel.textContent = reason.label;
      const rDetail = document.createElement('div');
      rDetail.className = 'reason-detail';
      rDetail.textContent = reason.detail;
      copy.append(rLabel, rDetail);

      item.append(arrow, copy);
      reasonsWrap.appendChild(item);
    }
    container.appendChild(reasonsWrap);
  }
}

function normalizeUrlForCompare(url: string): string {
  try {
    const parsed = new URL(url);
    parsed.hash = '';
    return parsed.href;
  } catch {
    return url.split('#')[0] ?? url;
  }
}

async function initPopup(): Promise<void> {
  const statusPill = document.getElementById('runtime-pill');
  const currentResultEl = document.getElementById('current-result');
  const manualForm = document.getElementById('manual-form') as HTMLFormElement | null;
  const manualTitleInput = document.getElementById('manual-title') as HTMLInputElement | null;
  const manualTextInput = document.getElementById('manual-text') as HTMLTextAreaElement | null;
  const analyzeBtn = document.getElementById('analyze-btn') as HTMLButtonElement | null;
  const clearCacheBtn = document.getElementById('clear-cache-btn') as HTMLButtonElement | null;
  const manualErrorEl = document.getElementById('manual-error');
  const manualResultEl = document.getElementById('manual-result');

  // 1. Load runtime backend status
  try {
    const statusRes = (await chrome.runtime.sendMessage({
      type: 'GET_RUNTIME_STATUS',
    })) as ExtensionResponse<RuntimeStatus> | undefined;
    if (statusPill && statusRes?.ok) {
      statusPill.textContent = `${backendLabel(statusRes.data.backend)}${
        statusRes.data.isPlaceholderModel ? ' · fallback' : ''
      }`;
    } else if (statusPill) {
      statusPill.textContent = 'Unavailable';
    }
  } catch {
    if (statusPill) statusPill.textContent = 'Unavailable';
  }

  // 2. Load last cached score for active tab
  if (currentResultEl) {
    try {
      const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
      const res = (await chrome.runtime.sendMessage({
        type: 'GET_LAST_SCORE',
        tabId: activeTab?.id,
      })) as ExtensionResponse<ScoreResult | null> | undefined;

      const scoreUrl = res?.ok ? res.data?.jobMeta?.url : undefined;
      const tabUrl = activeTab?.url;
      const urlMatches =
        !tabUrl || !scoreUrl || normalizeUrlForCompare(tabUrl) === normalizeUrlForCompare(scoreUrl);

      if (res?.ok && res.data && urlMatches) {
        renderScoreResult(currentResultEl, res.data);
      } else {
        const p = document.createElement('p');
        p.className = 'empty-state';
        p.textContent =
          'No scored posting for this tab yet. Open a LinkedIn, Greenhouse, Lever, or Ashby job page, or paste text below.';
        currentResultEl.textContent = '';
        currentResultEl.appendChild(p);
      }
    } catch {
      const p = document.createElement('p');
      p.className = 'empty-state';
      p.textContent = 'Could not read current tab status.';
      currentResultEl.textContent = '';
      currentResultEl.appendChild(p);
    }
  }

  // 3. Manual JD analysis form
  manualForm?.addEventListener('submit', async (event) => {
    event.preventDefault();
    const text = manualTextInput?.value.trim() ?? '';
    const title = manualTitleInput?.value.trim() ?? '';

    if (manualErrorEl) {
      manualErrorEl.textContent = '';
      manualErrorEl.classList.add('hidden');
    }

    if (text.length < 20) {
      if (manualErrorEl) {
        manualErrorEl.textContent = 'Paste at least 20 characters of a job description.';
        manualErrorEl.classList.remove('hidden');
      }
      return;
    }

    if (analyzeBtn) {
      analyzeBtn.disabled = true;
      analyzeBtn.textContent = 'Analyzing...';
    }

    try {
      const res = (await chrome.runtime.sendMessage({
        type: 'SCORE_MANUAL_TEXT',
        text,
        title: title || undefined,
      })) as ExtensionResponse<ScoreResult> | undefined;

      if (!res || !res.ok) {
        if (manualErrorEl) {
          manualErrorEl.textContent = res?.error ?? 'Analysis failed.';
          manualErrorEl.classList.remove('hidden');
        }
        return;
      }

      if (manualResultEl) {
        manualResultEl.classList.remove('hidden');
        renderScoreResult(manualResultEl, res.data);
      }
    } catch (err) {
      if (manualErrorEl) {
        manualErrorEl.textContent =
          err instanceof Error ? err.message : 'Unexpected messaging error.';
        manualErrorEl.classList.remove('hidden');
      }
    } finally {
      if (analyzeBtn) {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = 'Analyze Text';
      }
    }
  });

  // 4. Clear session cache
  clearCacheBtn?.addEventListener('click', async () => {
    clearCacheBtn.disabled = true;
    try {
      await chrome.runtime.sendMessage({ type: 'CACHE_CLEAR' });
      clearCacheBtn.textContent = 'Cleared';
      window.setTimeout(() => {
        clearCacheBtn.textContent = 'Clear Cache';
        clearCacheBtn.disabled = false;
      }, 1200);
    } catch {
      clearCacheBtn.disabled = false;
    }
  });
}

document.addEventListener('DOMContentLoaded', () => {
  void initPopup();
});
