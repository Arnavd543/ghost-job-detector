import {
  type AshbyBoardIndex,
  type AtsTarget,
  buildAshbyVerification,
  fetchAshbyBoardIndex,
  parseAtsTarget,
  verifyAtsLiveness,
} from './ats_verify';
import { createManualJob } from './extractors/index';
import { sha256Hex } from './hash';
import type {
  AtsVerification,
  ExtensionMessage,
  ExtensionResponse,
  ExtractedJob,
  OffscreenScoreRequestMessage,
  OffscreenStatusRequestMessage,
  RuntimeStatus,
  ScoreResult,
} from './types';

const OFFSCREEN_DOCUMENT_PATH = 'offscreen.html';
const SCORE_CACHE_PREFIX = 'score:';
const TAB_CACHE_PREFIX = 'tab:';
const ATS_CACHE_PREFIX = 'ats:';
const ATS_CACHE_TTL_MS = 15 * 60 * 1000;

interface CachedAtsEntry {
  result: AtsVerification;
  expiresAt: number;
}

interface CachedAshbyBoardEntry {
  jobs: AshbyBoardIndex;
  expiresAt: number;
}

let creatingOffscreen: Promise<void> | null = null;

export function resetOffscreenStateForTests(): void {
  creatingOffscreen = null;
}

async function hasExistingOffscreenDocument(): Promise<boolean> {
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_DOCUMENT_PATH);
  if (typeof chrome.runtime.getContexts === 'function') {
    const contexts = await chrome.runtime.getContexts({
      contextTypes: ['OFFSCREEN_DOCUMENT' as chrome.runtime.ContextType],
      documentUrls: [offscreenUrl],
    });
    return contexts.length > 0;
  }
  return false;
}

/**
 * Singleton-guarded creation of the MV3 offscreen document.
 * Prevents race conditions when multiple tabs request scoring simultaneously.
 */
export async function ensureOffscreenDocument(): Promise<void> {
  if (await hasExistingOffscreenDocument()) {
    return;
  }

  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }

  creatingOffscreen = (async () => {
    try {
      await chrome.offscreen.createDocument({
        url: OFFSCREEN_DOCUMENT_PATH,
        reasons: [chrome.offscreen.Reason.WORKERS],
        justification: 'Run local ONNX/WebGPU/WASM job risk inference outside the MV3 service worker.',
      });
    } catch (err) {
      // Chrome throws if another call beat us to creating the single offscreen document.
      const msg = err instanceof Error ? err.message : String(err);
      if (!/single offscreen document/i.test(msg)) {
        throw err;
      }
    } finally {
      creatingOffscreen = null;
    }
  })();

  await creatingOffscreen;
}

function normalizeJobForHash(job: ExtractedJob): string {
  return JSON.stringify({
    platform: job.platform,
    title: job.title.trim().toLowerCase(),
    company: job.company.trim().toLowerCase(),
    location: (job.location ?? '').trim().toLowerCase(),
    description: job.description.trim(),
    daysOpen: job.daysOpen ?? null,
    reposted: Boolean(job.reposted),
    hasCompensation: Boolean(job.hasCompensation),
    hasCompanyLogo: Boolean(job.hasCompanyLogo),
    remoteFlag: Boolean(job.remoteFlag),
    atsJobId: job.atsJobId ?? null,
  });
}

async function getSessionItem<T>(key: string): Promise<T | undefined> {
  const storage = chrome.storage?.session;
  if (!storage) return undefined;
  const result = await storage.get(key);
  return result[key] as T | undefined;
}

async function setSessionItem<T>(key: string, value: T): Promise<void> {
  const storage = chrome.storage?.session;
  if (!storage) return;
  try {
    await storage.set({ [key]: value });
  } catch {
    try {
      await storage.clear();
      await storage.set({ [key]: value });
    } catch {
      // Swallow secondary storage quota failure so scoring still returns
    }
  }
}

async function removeSessionItem(key: string): Promise<void> {
  const storage = chrome.storage?.session;
  if (!storage || typeof storage.remove !== 'function') return;
  try {
    await storage.remove(key);
  } catch {
    // Ignore storage removal errors
  }
}

async function getCachedAtsResult(target: AtsTarget): Promise<AtsVerification | undefined> {
  const now = Date.now();
  if (target.platform === 'ashby') {
    const boardKey = `${ATS_CACHE_PREFIX}ashby:${target.boardToken}`;
    const cached = await getSessionItem<CachedAshbyBoardEntry>(boardKey);
    if (cached && cached.expiresAt > now) {
      return buildAshbyVerification(target, cached.jobs, now);
    }
    return undefined;
  }

  const atsKey = `${ATS_CACHE_PREFIX}${target.platform}:${target.boardToken}:${target.jobId}`;
  const cached = await getSessionItem<CachedAtsEntry>(atsKey);
  if (cached && cached.expiresAt > now) {
    return cached.result;
  }
  return undefined;
}

async function fetchAndCacheAts(target: AtsTarget): Promise<AtsVerification> {
  if (target.platform === 'ashby') {
    const boardRes = await fetchAshbyBoardIndex(target);
    if (!boardRes.ok) {
      return boardRes.verification;
    }
    const boardKey = `${ATS_CACHE_PREFIX}ashby:${target.boardToken}`;
    await setSessionItem<CachedAshbyBoardEntry>(boardKey, {
      jobs: boardRes.jobs,
      expiresAt: Date.now() + ATS_CACHE_TTL_MS,
    });
    return buildAshbyVerification(target, boardRes.jobs, boardRes.checkedAt);
  }

  const verification = await verifyAtsLiveness(target);
  if (verification.status === 'active' || verification.status === 'missing') {
    const atsKey = `${ATS_CACHE_PREFIX}${target.platform}:${target.boardToken}:${target.jobId}`;
    await setSessionItem<CachedAtsEntry>(atsKey, {
      result: verification,
      expiresAt: Date.now() + ATS_CACHE_TTL_MS,
    });
  }
  return verification;
}

async function requestOffscreenScore(
  job: ExtractedJob,
  contentHash: string,
  atsVerification?: AtsVerification,
): Promise<ScoreResult> {
  await ensureOffscreenDocument();
  const payload: OffscreenScoreRequestMessage = {
    type: 'OFFSCREEN_SCORE_REQUEST',
    job,
    atsVerification,
    contentHash,
  };
  const response = (await chrome.runtime.sendMessage(payload)) as ExtensionResponse<ScoreResult> | undefined;
  if (!response || !response.ok) {
    throw new Error(response?.error ?? 'Offscreen document did not respond.');
  }
  return response.data;
}

async function requestOffscreenStatus(): Promise<RuntimeStatus> {
  await ensureOffscreenDocument();
  const payload: OffscreenStatusRequestMessage = {
    type: 'OFFSCREEN_STATUS_REQUEST',
  };
  const response = (await chrome.runtime.sendMessage(payload)) as ExtensionResponse<RuntimeStatus> | undefined;
  if (!response || !response.ok) {
    throw new Error(response?.error ?? 'Failed to fetch offscreen runtime status.');
  }
  return response.data;
}

function isTransientOnnxFailure(result: ScoreResult): boolean {
  return (
    result.modelMode === 'heuristic_fallback' &&
    Boolean(result.notice?.includes('ONNX inference failed'))
  );
}

export async function scoreJobWithCache(
  job: ExtractedJob,
  options?: { tabId?: number; skipCache?: boolean; skipAts?: boolean },
): Promise<ScoreResult> {
  const contentHash = await sha256Hex(normalizeJobForHash(job));
  const scoreKey = `${SCORE_CACHE_PREFIX}${contentHash}`;

  if (!options?.skipCache) {
    const cached = await getSessionItem<ScoreResult>(scoreKey);
    if (cached) {
      const hit: ScoreResult = { ...cached, cacheHit: true };
      if (options?.tabId !== undefined) {
        await setSessionItem(`${TAB_CACHE_PREFIX}${options.tabId}`, hit);
      }
      return hit;
    }
  }

  let atsVerification: AtsVerification | undefined;
  if (!options?.skipAts) {
    const target = parseAtsTarget(job.url, job);
    if (target) {
      atsVerification = await getCachedAtsResult(target);
      if (!atsVerification) {
        // Warm up offscreen ONNX/WASM engine concurrently with the uncached ATS HTTP check
        const [, fetched] = await Promise.all([
          requestOffscreenStatus().catch(() => undefined),
          fetchAndCacheAts(target),
        ]);
        atsVerification = fetched;
      }
    }
  }

  const result = await requestOffscreenScore(job, contentHash, atsVerification);

  if (!isTransientOnnxFailure(result)) {
    await setSessionItem(scoreKey, result);
  }
  if (options?.tabId !== undefined) {
    await setSessionItem(`${TAB_CACHE_PREFIX}${options.tabId}`, result);
  }
  return result;
}

export async function handleBackgroundMessage(
  message: ExtensionMessage,
  sender?: chrome.runtime.MessageSender,
): Promise<ExtensionResponse<ScoreResult | RuntimeStatus | null>> {
  try {
    switch (message.type) {
      case 'SCORE_JOB': {
        const result = await scoreJobWithCache(message.job, {
          tabId: sender?.tab?.id,
          skipCache: message.skipCache,
          skipAts: message.skipAts,
        });
        return { ok: true, data: result };
      }

      case 'SCORE_MANUAL_TEXT': {
        const job = createManualJob(message.text, message.title, message.company);
        const result = await scoreJobWithCache(job, { skipAts: true });
        return { ok: true, data: result };
      }

      case 'GET_LAST_SCORE': {
        const tabId = message.tabId ?? sender?.tab?.id;
        if (tabId === undefined) {
          return { ok: true, data: null };
        }
        const last = await getSessionItem<ScoreResult>(`${TAB_CACHE_PREFIX}${tabId}`);
        return { ok: true, data: last ?? null };
      }

      case 'GET_RUNTIME_STATUS': {
        const status = await requestOffscreenStatus();
        return { ok: true, data: status };
      }

      case 'CLEAR_TAB_SCORE': {
        const tabId = sender?.tab?.id;
        if (tabId !== undefined) {
          await removeSessionItem(`${TAB_CACHE_PREFIX}${tabId}`);
        }
        return { ok: true, data: null };
      }

      case 'CACHE_CLEAR': {
        await chrome.storage?.session?.clear();
        return { ok: true, data: null };
      }

      default:
        return { ok: false, error: `Unsupported message type in background router.` };
    }
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : 'Unexpected background error.',
    };
  }
}

// Only register global listener when running as an actual extension service worker
if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
  chrome.runtime.onMessage.addListener((message: ExtensionMessage, sender, sendResponse) => {
    if (
      message?.type === 'OFFSCREEN_SCORE_REQUEST' ||
      message?.type === 'OFFSCREEN_STATUS_REQUEST'
    ) {
      return false;
    }
    handleBackgroundMessage(message, sender).then(sendResponse);
    return true;
  });
}
