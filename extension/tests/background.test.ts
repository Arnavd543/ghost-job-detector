import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ensureOffscreenDocument,
  handleBackgroundMessage,
  resetOffscreenStateForTests,
} from '../src/background';
import type { ExtractedJob, ScoreResult } from '../src/types';

function makeFakeScore(contentHash: string, title = 'Engineer'): ScoreResult {
  return {
    ghostScore: 0.22,
    scamScore: 0.14,
    overallScore: 0.22,
    ghostTier: 'low',
    scamTier: 'low',
    overallTier: 'low',
    backend: 'heuristic',
    modelMode: 'heuristic_fallback',
    isPlaceholderModel: true,
    modelVersion: '1.0.0',
    latencyMs: 1.5,
    cacheHit: false,
    reasons: [],
    contentHash,
    scoredAt: Date.now(),
    jobMeta: { platform: 'linkedin', title, company: 'Acme', url: 'https://www.linkedin.com/jobs/view/1' },
  };
}

function setupChromeMock() {
  const sessionStore = new Map<string, unknown>();
  const getContexts = vi.fn().mockResolvedValue([]);
  const createDocument = vi.fn().mockImplementation(async () => {
    await new Promise((r) => setTimeout(r, 15));
  });
  const sendMessage = vi.fn().mockImplementation(async (msg: { type: string; contentHash?: string; job?: ExtractedJob }) => {
    if (msg.type === 'OFFSCREEN_SCORE_REQUEST') {
      return {
        ok: true,
        data: makeFakeScore(msg.contentHash ?? 'hash', msg.job?.title),
      };
    }
    return { ok: true, data: null };
  });

  const chromeMock = {
    runtime: {
      getURL: (path: string) => `chrome-extension://test-id/${path}`,
      getContexts,
      sendMessage,
      onMessage: { addListener: vi.fn() },
    },
    offscreen: {
      Reason: { WORKERS: 'WORKERS' },
      createDocument,
    },
    storage: {
      session: {
        get: vi.fn(async (key: string) => ({ [key]: sessionStore.get(key) })),
        set: vi.fn(async (items: Record<string, unknown>) => {
          for (const [k, v] of Object.entries(items)) {
            sessionStore.set(k, v);
          }
        }),
        clear: vi.fn(async () => {
          sessionStore.clear();
        }),
      },
    },
  };

  vi.stubGlobal('chrome', chromeMock);
  return { sessionStore, getContexts, createDocument, sendMessage, chromeMock };
}

describe('background offscreen singleton and session cache', () => {
  beforeEach(() => {
    resetOffscreenStateForTests();
    vi.restoreAllMocks();
  });

  it('calls createDocument exactly ONCE for 5 concurrent ensureOffscreenDocument calls', async () => {
    const { createDocument } = setupChromeMock();

    await Promise.all([
      ensureOffscreenDocument(),
      ensureOffscreenDocument(),
      ensureOffscreenDocument(),
      ensureOffscreenDocument(),
      ensureOffscreenDocument(),
    ]);

    expect(createDocument).toHaveBeenCalledTimes(1);
  });

  it('skips createDocument when an offscreen document already exists', async () => {
    const { getContexts, createDocument } = setupChromeMock();
    getContexts.mockResolvedValue([{ contextType: 'OFFSCREEN_DOCUMENT' }]);

    await ensureOffscreenDocument();
    expect(createDocument).not.toHaveBeenCalled();
  });

  it('caches SCORE_JOB by content hash, differentiates jobs, serves GET_LAST_SCORE, and clears cache', async () => {
    const { sendMessage, sessionStore } = setupChromeMock();

    const jobA: ExtractedJob = {
      platform: 'linkedin',
      url: 'https://www.linkedin.com/jobs/view/1',
      title: 'Frontend Engineer',
      company: 'Acme',
      description: 'Build UIs in TypeScript and React.',
      extractedAt: Date.now(),
    };
    const jobB: ExtractedJob = {
      ...jobA,
      title: 'Backend Engineer',
      description: 'Build distributed APIs in Go.',
    };

    const sender = { tab: { id: 42 } } as chrome.runtime.MessageSender;

    const firstA = await handleBackgroundMessage({ type: 'SCORE_JOB', job: jobA, skipAts: true }, sender);
    expect(firstA.ok).toBe(true);
    if (!firstA.ok) throw new Error('expected ok');
    expect((firstA.data as ScoreResult).cacheHit).toBe(false);
    expect(sendMessage).toHaveBeenCalledTimes(1);

    const secondA = await handleBackgroundMessage({ type: 'SCORE_JOB', job: jobA, skipAts: true }, sender);
    expect(secondA.ok).toBe(true);
    if (!secondA.ok) throw new Error('expected ok');
    expect((secondA.data as ScoreResult).cacheHit).toBe(true);
    expect(sendMessage).toHaveBeenCalledTimes(1);

    const firstB = await handleBackgroundMessage({ type: 'SCORE_JOB', job: jobB, skipAts: true }, sender);
    expect(firstB.ok).toBe(true);
    if (!firstB.ok) throw new Error('expected ok');
    expect((firstB.data as ScoreResult).cacheHit).toBe(false);
    expect(sendMessage).toHaveBeenCalledTimes(2);

    const lastScore = await handleBackgroundMessage({ type: 'GET_LAST_SCORE', tabId: 42 });
    expect(lastScore.ok).toBe(true);
    if (!lastScore.ok) throw new Error('expected ok');
    expect((lastScore.data as ScoreResult).jobMeta?.title).toBe('Backend Engineer');

    expect(sessionStore.size).toBeGreaterThan(0);
    const cleared = await handleBackgroundMessage({ type: 'CACHE_CLEAR' });
    expect(cleared.ok).toBe(true);
    expect(sessionStore.size).toBe(0);
  });

  it('scores manual text via SCORE_MANUAL_TEXT', async () => {
    setupChromeMock();
    const res = await handleBackgroundMessage({
      type: 'SCORE_MANUAL_TEXT',
      text: 'Remote TypeScript role paying $130,000 - $160,000.',
      title: 'Manual Role',
      company: 'TestCo',
    });
    expect(res.ok).toBe(true);
    if (!res.ok) throw new Error('expected ok');
    const data = res.data as ScoreResult;
    expect(data.overallScore).toBeGreaterThanOrEqual(0);
    expect(data.overallScore).toBeLessThanOrEqual(1);
    expect(data.contentHash.length).toBe(64);
  });
});
