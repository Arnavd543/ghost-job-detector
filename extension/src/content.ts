import { detectPlatform, extractJobFromDocument } from './extractors/index';
import type { ExtensionResponse, ScoreJobMessage, ScoreResult } from './types';
import { RiskBadgeController } from './ui/badge';

const badge = new RiskBadgeController();
let lastUrl = '';
let lastSignature = '';
let debounceTimer: number | null = null;
let inFlight = false;

function buildJobSignature(url: string, title: string, descLength: number): string {
  return `${url}::${title.trim()}::${descLength}`;
}

async function analyzeCurrentPage(force = false): Promise<void> {
  const url = window.location.href;
  if (!detectPlatform(url)) {
    badge.remove();
    return;
  }

  const job = extractJobFromDocument(document, url);
  if (!job) {
    return;
  }

  const signature = buildJobSignature(url, job.title, job.description.length);
  if (!force && signature === lastSignature) {
    return;
  }
  if (inFlight && url === lastUrl) {
    return;
  }

  lastUrl = url;
  lastSignature = signature;
  inFlight = true;
  badge.showLoading();

  try {
    const message: ScoreJobMessage = {
      type: 'SCORE_JOB',
      job,
    };
    const response = (await chrome.runtime.sendMessage(message)) as
      | ExtensionResponse<ScoreResult>
      | undefined;

    // Ignore stale response if user navigated to another posting while scoring
    if (window.location.href !== url) {
      return;
    }

    if (!response || !response.ok) {
      badge.showError(response?.error ?? 'Background service unavailable.');
      return;
    }
    badge.showScore(response.data);
  } catch (err) {
    if (window.location.href === url) {
      badge.showError(err instanceof Error ? err.message : 'Messaging error.');
    }
  } finally {
    inFlight = false;
  }
}

function scheduleAnalysis(delayMs = 550): void {
  if (debounceTimer !== null) {
    window.clearTimeout(debounceTimer);
  }
  debounceTimer = window.setTimeout(() => {
    debounceTimer = null;
    void analyzeCurrentPage(false);
  }, delayMs);
}

// Initial pass on document_idle
scheduleAnalysis(200);

// Watch SPA navigation (LinkedIn split-pane, Greenhouse/Ashby routers)
let observedUrl = window.location.href;
const observer = new MutationObserver(() => {
  const currentUrl = window.location.href;
  if (currentUrl !== observedUrl) {
    observedUrl = currentUrl;
    lastSignature = '';
    scheduleAnalysis(450);
    return;
  }
  if (detectPlatform(currentUrl)) {
    scheduleAnalysis(700);
  }
});

if (document.body) {
  observer.observe(document.body, {
    childList: true,
    subtree: true,
  });
}

window.addEventListener('popstate', () => {
  lastSignature = '';
  scheduleAnalysis(400);
});
