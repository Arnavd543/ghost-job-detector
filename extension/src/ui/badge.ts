import type { AtsVerification, ExecutionBackend, RiskTier, ScoreResult } from '../types';

const HOST_ID = 'ghost-job-detector-root';

const TIER_COLORS: Record<RiskTier, { bg: string; fg: string; border: string; label: string }> = {
  low: {
    bg: 'rgba(16, 185, 129, 0.14)',
    fg: '#34d399',
    border: 'rgba(16, 185, 129, 0.42)',
    label: 'Low',
  },
  medium: {
    bg: 'rgba(245, 158, 11, 0.15)',
    fg: '#fbbf24',
    border: 'rgba(245, 158, 11, 0.45)',
    label: 'Med',
  },
  high: {
    bg: 'rgba(239, 68, 68, 0.16)',
    fg: '#f87171',
    border: 'rgba(239, 68, 68, 0.5)',
    label: 'High',
  },
};

function formatBackend(backend: ExecutionBackend): string {
  switch (backend) {
    case 'webgpu':
      return 'WebGPU';
    case 'wasm':
      return 'WASM';
    default:
      return 'Heuristic';
  }
}

function formatAts(ats?: AtsVerification): { text: string; color: string } {
  if (!ats || ats.status === 'skipped') {
    return { text: 'ATS N/A', color: '#94a3b8' };
  }
  switch (ats.status) {
    case 'active':
      return { text: 'ATS Active', color: '#34d399' };
    case 'missing':
      return { text: 'ATS Missing', color: '#f87171' };
    case 'error':
      return { text: 'ATS Error', color: '#fbbf24' };
    default:
      return { text: 'ATS Unknown', color: '#94a3b8' };
  }
}

const BADGE_STYLES = `
  :host {
    all: initial;
    position: fixed;
    right: 20px;
    bottom: 20px;
    z-index: 2147483640;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    color: #f1f5f9;
    font-size: 13px;
    line-height: 1.4;
  }

  * {
    box-sizing: border-box;
  }

  .card {
    width: 318px;
    background: rgba(15, 23, 42, 0.96);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 14px;
    box-shadow: 0 18px 40px rgba(2, 6, 23, 0.45), 0 0 0 1px rgba(255, 255, 255, 0.04) inset;
    backdrop-filter: blur(12px);
    overflow: hidden;
  }

  .header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 11px 12px 9px;
    gap: 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.14);
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 7px;
    font-weight: 600;
    font-size: 12px;
    letter-spacing: 0.02em;
    color: #e2e8f0;
  }

  .dot-brand {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    flex-shrink: 0;
  }

  .actions {
    display: flex;
    align-items: center;
    gap: 4px;
  }

  button.icon-btn {
    appearance: none;
    border: 1px solid transparent;
    background: transparent;
    color: #94a3b8;
    border-radius: 6px;
    width: 24px;
    height: 24px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    font-size: 13px;
    padding: 0;
  }

  button.icon-btn:hover {
    background: rgba(148, 163, 184, 0.15);
    color: #f8fafc;
  }

  .scores {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    padding: 10px 12px 8px;
  }

  .pill {
    border-radius: 10px;
    padding: 8px 10px;
    border: 1px solid;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .pill-label {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #cbd5e1;
    font-weight: 600;
  }

  .pill-value {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    font-weight: 700;
    font-size: 17px;
  }

  .pill-tier {
    font-size: 11px;
    font-weight: 600;
  }

  .meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 0 12px 9px;
    font-size: 11px;
    color: #94a3b8;
  }

  .meta-group {
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .badge-backend {
    background: rgba(51, 65, 85, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 999px;
    padding: 1px 7px;
    font-size: 10px;
    color: #e2e8f0;
    font-weight: 600;
  }

  .ats-status {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11px;
    font-weight: 500;
  }

  .ats-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    flex-shrink: 0;
  }

  .notice {
    margin: 0 12px 9px;
    padding: 6px 8px;
    border-radius: 8px;
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.28);
    color: #fcd34d;
    font-size: 10.5px;
    line-height: 1.35;
  }

  .toggle-row {
    width: 100%;
    appearance: none;
    border: none;
    border-top: 1px solid rgba(148, 163, 184, 0.14);
    background: rgba(30, 41, 59, 0.55);
    color: #cbd5e1;
    padding: 7px 12px;
    font-size: 11px;
    font-weight: 600;
    display: flex;
    align-items: center;
    justify-content: space-between;
    cursor: pointer;
  }

  .toggle-row:hover {
    background: rgba(51, 65, 85, 0.65);
    color: #f8fafc;
  }

  .reasons {
    padding: 8px 12px 11px;
    border-top: 1px solid rgba(148, 163, 184, 0.12);
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .reason {
    display: flex;
    align-items: flex-start;
    gap: 7px;
    font-size: 11.5px;
  }

  .arrow {
    font-size: 10px;
    margin-top: 2px;
    flex-shrink: 0;
  }

  .arrow.up {
    color: #f87171;
  }

  .arrow.down {
    color: #34d399;
  }

  .reason-label {
    font-weight: 600;
    color: #e2e8f0;
  }

  .reason-detail {
    color: #94a3b8;
    font-size: 10.5px;
  }

  .loading-body {
    padding: 12px;
    color: #cbd5e1;
    font-size: 12px;
    display: flex;
    align-items: center;
    gap: 9px;
  }

  .spinner {
    width: 14px;
    height: 14px;
    border-radius: 50%;
    border: 2px solid rgba(148, 163, 184, 0.25);
    border-top-color: #10b981;
    animation: spin 0.7s linear infinite;
  }

  .error-body {
    padding: 10px 12px 12px;
    color: #fca5a5;
    font-size: 11.5px;
  }

  @keyframes spin {
    to {
      transform: rotate(360deg);
    }
  }
`;

export class RiskBadgeController {
  private host: HTMLElement | null = null;
  private shadow: ShadowRoot | null = null;
  private expanded = false;
  private dismissedKey: string | null = null;
  private lastKey: string | null = null;
  private lastResult: ScoreResult | null = null;

  private ensureRoot(): ShadowRoot {
    if (this.host && this.shadow && document.documentElement.contains(this.host)) {
      return this.shadow;
    }
    const existing = document.getElementById(HOST_ID);
    if (existing) {
      existing.remove();
    }
    const host = document.createElement('div');
    host.id = HOST_ID;
    const shadow = host.attachShadow({ mode: 'open' });
    document.documentElement.appendChild(host);
    this.host = host;
    this.shadow = shadow;
    return shadow;
  }

  private renderShell(content: HTMLElement): void {
    const shadow = this.ensureRoot();
    shadow.textContent = '';

    const style = document.createElement('style');
    style.textContent = BADGE_STYLES;
    shadow.appendChild(style);
    shadow.appendChild(content);
  }

  private buildHeader(onDismiss: () => void): HTMLElement {
    const header = document.createElement('div');
    header.className = 'header';

    const brand = document.createElement('div');
    brand.className = 'brand';
    const dot = document.createElement('span');
    dot.className = 'dot-brand';
    const title = document.createElement('span');
    title.textContent = 'Ghost Job Detector';
    brand.append(dot, title);

    const actions = document.createElement('div');
    actions.className = 'actions';
    const closeBtn = document.createElement('button');
    closeBtn.className = 'icon-btn';
    closeBtn.type = 'button';
    closeBtn.title = 'Dismiss badge';
    closeBtn.setAttribute('aria-label', 'Dismiss badge');
    closeBtn.textContent = '×';
    closeBtn.addEventListener('click', onDismiss);
    actions.appendChild(closeBtn);

    header.append(brand, actions);
    return header;
  }

  public showLoading(message = 'Analyzing job posting locally...', key?: string): void {
    const effectiveKey = key ?? this.lastKey;
    if (effectiveKey && this.dismissedKey !== null && effectiveKey === this.dismissedKey) {
      return;
    }
    if (!effectiveKey && this.dismissedKey !== null) {
      return;
    }
    if (key) {
      if (this.dismissedKey !== null && key !== this.dismissedKey) {
        this.dismissedKey = null;
      }
      this.lastKey = key;
    }
    const card = document.createElement('div');
    card.className = 'card';
    card.appendChild(this.buildHeader(() => this.dismiss()));

    const body = document.createElement('div');
    body.className = 'loading-body';
    const spinner = document.createElement('div');
    spinner.className = 'spinner';
    const text = document.createElement('span');
    text.textContent = message;
    body.append(spinner, text);
    card.appendChild(body);

    this.renderShell(card);
  }

  public showError(errorMessage: string, key?: string): void {
    const effectiveKey = key ?? this.lastKey;
    if (effectiveKey && this.dismissedKey !== null && effectiveKey === this.dismissedKey) {
      return;
    }
    if (!effectiveKey && this.dismissedKey !== null) {
      return;
    }
    if (key) {
      if (this.dismissedKey !== null && key !== this.dismissedKey) {
        this.dismissedKey = null;
      }
      this.lastKey = key;
    }
    const card = document.createElement('div');
    card.className = 'card';
    card.appendChild(this.buildHeader(() => this.dismiss()));

    const body = document.createElement('div');
    body.className = 'error-body';
    body.textContent = `Could not score posting: ${errorMessage}`;
    card.appendChild(body);

    this.renderShell(card);
  }

  public showScore(result: ScoreResult): void {
    const key = result.jobMeta?.url || result.contentHash;
    if (this.dismissedKey !== null && key === this.dismissedKey) {
      return;
    }
    if (this.dismissedKey !== null && key !== this.dismissedKey) {
      this.dismissedKey = null;
    }
    this.lastKey = key;
    this.lastResult = result;
    this.renderScoreCard(result);
  }

  private renderScoreCard(result: ScoreResult): void {
    const card = document.createElement('div');
    card.className = 'card';
    card.appendChild(this.buildHeader(() => this.dismiss()));

    const scores = document.createElement('div');
    scores.className = 'scores';

    scores.appendChild(this.buildPill('Ghost Risk', result.ghostScore, result.ghostTier));
    scores.appendChild(this.buildPill('Scam Risk', result.scamScore, result.scamTier));
    card.appendChild(scores);

    const meta = document.createElement('div');
    meta.className = 'meta';

    const leftMeta = document.createElement('div');
    leftMeta.className = 'meta-group';
    const backendEl = document.createElement('span');
    backendEl.className = 'badge-backend';
    backendEl.textContent = formatBackend(result.backend);
    const latencyEl = document.createElement('span');
    latencyEl.textContent = result.cacheHit
      ? 'Cached'
      : `${Math.round(result.latencyMs)} ms`;
    leftMeta.append(backendEl, latencyEl);

    const atsInfo = formatAts(result.atsVerification);
    const atsEl = document.createElement('span');
    atsEl.className = 'ats-status';
    const atsDot = document.createElement('span');
    atsDot.className = 'ats-dot';
    atsDot.style.background = atsInfo.color;
    const atsText = document.createElement('span');
    atsText.textContent = atsInfo.text;
    atsEl.append(atsDot, atsText);

    meta.append(leftMeta, atsEl);
    card.appendChild(meta);

    if (result.notice || result.isPlaceholderModel || result.modelMode === 'heuristic_fallback') {
      const notice = document.createElement('div');
      notice.className = 'notice';
      notice.textContent =
        result.notice ?? 'Placeholder fallback scorer active — awaiting trained ONNX model.';
      card.appendChild(notice);
    }

    if (result.reasons.length > 0) {
      const toggle = document.createElement('button');
      toggle.className = 'toggle-row';
      toggle.type = 'button';
      const label = document.createElement('span');
      label.textContent = `Top ${result.reasons.length} reasons`;
      const caret = document.createElement('span');
      caret.textContent = this.expanded ? '▾' : '▸';
      toggle.append(label, caret);
      toggle.addEventListener('click', () => {
        this.expanded = !this.expanded;
        if (this.lastResult) {
          this.renderScoreCard(this.lastResult);
        }
      });
      card.appendChild(toggle);

      if (this.expanded) {
        const list = document.createElement('div');
        list.className = 'reasons';
        for (const reason of result.reasons) {
          const item = document.createElement('div');
          item.className = 'reason';

          const arrow = document.createElement('span');
          const up = reason.direction === 'increases_risk';
          arrow.className = `arrow ${up ? 'up' : 'down'}`;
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
          list.appendChild(item);
        }
        card.appendChild(list);
      }
    }

    this.renderShell(card);
  }

  private buildPill(title: string, score: number, tier: RiskTier): HTMLElement {
    const style = TIER_COLORS[tier];
    const pill = document.createElement('div');
    pill.className = 'pill';
    pill.style.background = style.bg;
    pill.style.borderColor = style.border;

    const lbl = document.createElement('div');
    lbl.className = 'pill-label';
    lbl.textContent = title;

    const valRow = document.createElement('div');
    valRow.className = 'pill-value';
    valRow.style.color = style.fg;

    const pct = document.createElement('span');
    pct.textContent = `${Math.round(score * 100)}%`;

    const tierSpan = document.createElement('span');
    tierSpan.className = 'pill-tier';
    tierSpan.textContent = style.label;

    valRow.append(pct, tierSpan);
    pill.append(lbl, valRow);
    return pill;
  }

  public dismiss(): void {
    this.dismissedKey = this.lastKey ?? '__dismissed__';
    this.remove();
  }

  public remove(): void {
    if (this.host) {
      this.host.remove();
      this.host = null;
      this.shadow = null;
    }
  }
}
