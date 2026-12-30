import { detectPlatform, extractJobFromDocument } from './extractors/index';
import type { ExtensionResponse, ScoreJobMessage, ScoreResult } from './types';
import { RiskBadgeController } from './ui/badge';

const TITLE_SNAPSHOT_SELECTORS =
  '.job-details-jobs-unified-top-card__job-title h1, .job-details-jobs-unified-top-card__job-title, .jobs-unified-top-card__job-title, .top-card-layout__title, #header .app-title, .job__title h1, .posting-headline h2, h1[class*="jobTitle"], h1';

const badge = new RiskBadgeController();
let lastUrl = '';
let lastSignature = '';
let clearedForUrl = '';
let observedUrl = window.location.href;
let observedTitle = '';
let debounceTimer: number | null = null;
let requestSeq = 0;
let scoringActive = false;
let pendingRescore = false;

function buildJobSignature(url: string, title: string, descLength: number): string {
  return `${url}::${title.trim()}::${descLength}`;
}

function getTitleSnapshot(): string {
  const el = document.querySelector(TITLE_SNAPSHOT_SELECTORS);
  return el?.textContent?.trim() ?? '';
}

function clearTabScoreOnce(url: string): void {
  if (clearedForUrl === url) return;
  clearedForUrl = url;
  lastUrl = '';
  lastSignature = '';
  badge.remove();
  try {
    const maybePromise = chrome.runtime.sendMessage({ type: 'CLEAR_TAB_SCORE' });
    if (maybePromise && typeof maybePromise.catch === 'function') {
      maybePromise.catch(() => {});
    }
  } catch {
    // Ignore disconnected extension context errors
  }
}

async function analyzeCurrentPage(force = false): Promise<void> {
  const url = window.location.href;
  if (!detectPlatform(url)) {
    clearTabScoreOnce(url);
    return;
  }
  clearedForUrl = '';

  const job = extractJobFromDocument(document, url);
  if (!job) {
    return;
  }

  const signature = buildJobSignature(url, job.title, job.description.length);
  if (!force && signature === lastSignature) {
    return;
  }

  if (scoringActive) {
    pendingRescore = true;
    if (url !== lastUrl || signature !== lastSignature) {
      // Bump sequence so the in-flight response for the previous posting is discarded
      requestSeq += 1;
    }
    return;
  }

  const mySeq = ++requestSeq;
  lastUrl = url;
  lastSignature = signature;
  scoringActive = true;
  badge.showLoading(undefined, url);

  try {
    const message: ScoreJobMessage = {
      type: 'SCORE_JOB',
      job,
    };
    const response = (await chrome.runtime.sendMessage(message)) as
      | ExtensionResponse<ScoreResult>
      | undefined;

    // Ignore stale response if a newer request started or user navigated away
    if (mySeq !== requestSeq || window.location.href !== url) {
      return;
    }

    if (!response || !response.ok) {
      badge.showError(response?.error ?? 'Background service unavailable.', url);
      return;
    }
    badge.showScore(response.data);
  } catch (err) {
    if (mySeq === requestSeq && window.location.href === url) {
      badge.showError(err instanceof Error ? err.message : 'Messaging error.', url);
    }
  } finally {
    scoringActive = false;
    if (pendingRescore) {
      pendingRescore = false;
      void analyzeCurrentPage(false);
    }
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
observedTitle = getTitleSnapshot();
scheduleAnalysis(200);

// Watch SPA navigation (LinkedIn split-pane, Greenhouse/Ashby routers)
const observer = new MutationObserver(() => {
  const currentUrl = window.location.href;
  const currentTitle = getTitleSnapshot();

  if (currentUrl !== observedUrl) {
    observedUrl = currentUrl;
    observedTitle = currentTitle;
    lastSignature = '';
    if (!detectPlatform(currentUrl)) {
      clearTabScoreOnce(currentUrl);
      return;
    }
    scheduleAnalysis(450);
    return;
  }

  if (!detectPlatform(currentUrl)) {
    return;
  }

  if (currentTitle !== observedTitle) {
    observedTitle = currentTitle;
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
  observedUrl = window.location.href;
  observedTitle = getTitleSnapshot();
  lastSignature = '';
  if (!detectPlatform(observedUrl)) {
    clearTabScoreOnce(observedUrl);
    return;
  }
  scheduleAnalysis(400);
});
