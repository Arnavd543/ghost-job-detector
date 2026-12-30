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
        remove: vi.fn(async (key: string) => {
          sessionStore.delete(key);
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

  it('does NOT cache scoreKey when modelMode is heuristic_fallback due to ONNX inference failure', async () => {
    const { sendMessage, sessionStore } = setupChromeMock();
    sendMessage.mockImplementation(async (msg: { type: string; contentHash?: string; job?: ExtractedJob }) => {
      if (msg.type === 'OFFSCREEN_SCORE_REQUEST') {
        return {
          ok: true,
          data: {
            ...makeFakeScore(msg.contentHash ?? 'hash', msg.job?.title),
            modelMode: 'heuristic_fallback',
            notice: 'ONNX inference failed (boom); fell back to heuristic scoring.',
          },
        };
      }
      return { ok: true, data: null };
    });

    const job: ExtractedJob = {
      platform: 'linkedin',
      url: 'https://www.linkedin.com/jobs/view/99',
      title: 'Staff Engineer',
      company: 'Acme',
      description: 'Lead architecture across services.',
      extractedAt: Date.now(),
    };
    const sender = { tab: { id: 7 } } as chrome.runtime.MessageSender;

    const first = await handleBackgroundMessage({ type: 'SCORE_JOB', job, skipAts: true }, sender);
    expect(first.ok).toBe(true);
    const scoreKeys = Array.from(sessionStore.keys()).filter((k) => k.startsWith('score:'));
    expect(scoreKeys).toEqual([]);
    expect(sessionStore.has('tab:7')).toBe(true);

    // Next request must re-hit offscreen instead of serving a stale fallback cache entry
    await handleBackgroundMessage({ type: 'SCORE_JOB', job, skipAts: true }, sender);
    expect(sendMessage).toHaveBeenCalledTimes(2);
  });

  it('recovers from chrome.storage.session.set quota error by clearing and retrying once', async () => {
    const { chromeMock, sessionStore } = setupChromeMock();
    let failOnce = true;
    chromeMock.storage.session.set = vi.fn(async (items: Record<string, unknown>) => {
      if (failOnce) {
        failOnce = false;
        throw new Error('QUOTA_BYTES quota exceeded');
      }
      for (const [k, v] of Object.entries(items)) {
        sessionStore.set(k, v);
      }
    });

    const job: ExtractedJob = {
      platform: 'linkedin',
      url: 'https://www.linkedin.com/jobs/view/100',
      title: 'SRE',
      company: 'Acme',
      description: 'Keep production reliable.',
      extractedAt: Date.now(),
    };
    const res = await handleBackgroundMessage({ type: 'SCORE_JOB', job, skipAts: true });
    expect(res.ok).toBe(true);
    expect(chromeMock.storage.session.clear).toHaveBeenCalledTimes(1);
    expect(chromeMock.storage.session.set).toHaveBeenCalled();
  });

  it('caches Ashby board index per board token, resolves missing UUIDs with 0 extra fetches, and invalidates on CACHE_CLEAR', async () => {
    setupChromeMock();
    const uuid1 = 'aaaaaaaa-1111-4222-8333-444444444444';
    const uuid2 = 'bbbbbbbb-1111-4222-8333-444444444444';
    const uuidMissing = 'cccccccc-1111-4222-8333-444444444444';

    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          jobs: [
            { id: uuid1, publishedAt: '2026-06-01T00:00:00Z' },
            { id: uuid2, publishedAt: '2026-06-02T00:00:00Z' },
          ],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    );
    vi.stubGlobal('fetch', fetchMock);

    const makeAshbyJob = (id: string, title: string): ExtractedJob => ({
      platform: 'ashby',
      url: `https://jobs.ashbyhq.com/linear/${id}`,
      title,
      company: 'Linear',
      description: `Role description for ${title}.`,
      atsBoardToken: 'linear',
      atsJobId: id,
      extractedAt: Date.now(),
    });

    const r1 = await handleBackgroundMessage({ type: 'SCORE_JOB', job: makeAshbyJob(uuid1, 'Eng 1') });
    expect(r1.ok).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const r2 = await handleBackgroundMessage({ type: 'SCORE_JOB', job: makeAshbyJob(uuid2, 'Eng 2') });
    expect(r2.ok).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Missing UUID resolved from cached board with 0 additional fetches
    const rMissing = await handleBackgroundMessage({
      type: 'SCORE_JOB',
      job: makeAshbyJob(uuidMissing, 'Ghost Role'),
    });
    expect(rMissing.ok).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // CACHE_CLEAR invalidates Ashby board cache
    await handleBackgroundMessage({ type: 'CACHE_CLEAR' });
    await handleBackgroundMessage({ type: 'SCORE_JOB', job: makeAshbyJob(uuid1, 'Eng 1'), skipCache: true });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('CLEAR_TAB_SCORE removes tab:${tabId} from session storage', async () => {
    const { sessionStore } = setupChromeMock();
    const sender = { tab: { id: 55 } } as chrome.runtime.MessageSender;
    const job: ExtractedJob = {
      platform: 'linkedin',
      url: 'https://www.linkedin.com/jobs/view/55',
      title: 'Product Engineer',
      company: 'Acme',
      description: 'Ship great features.',
      extractedAt: Date.now(),
    };

    await handleBackgroundMessage({ type: 'SCORE_JOB', job, skipAts: true }, sender);
    expect(sessionStore.has('tab:55')).toBe(true);

    const clearRes = await handleBackgroundMessage({ type: 'CLEAR_TAB_SCORE' }, sender);
    expect(clearRes.ok).toBe(true);
    expect(sessionStore.has('tab:55')).toBe(false);
  });

  it('runs uncached ATS fetch concurrently with offscreen status warmup', async () => {
    const { sendMessage } = setupChromeMock();
    let resolveStatus!: () => void;
    let resolveFetch!: () => void;
    let statusStarted = false;
    let fetchStarted = false;
    let bothStartedSimultaneously = false;

    const statusDeferred = new Promise<void>((r) => {
      resolveStatus = r;
    });
    const fetchDeferred = new Promise<void>((r) => {
      resolveFetch = r;
    });

    sendMessage.mockImplementation(async (msg: { type: string; contentHash?: string; job?: ExtractedJob }) => {
      if (msg.type === 'OFFSCREEN_STATUS_REQUEST') {
        statusStarted = true;
        if (fetchStarted) {
          bothStartedSimultaneously = true;
          resolveFetch();
          resolveStatus();
        }
        await statusDeferred;
        return { ok: true, data: { initialized: true } };
      }
      if (msg.type === 'OFFSCREEN_SCORE_REQUEST') {
        return { ok: true, data: makeFakeScore(msg.contentHash ?? 'h', msg.job?.title) };
      }
      return { ok: true, data: null };
    });

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        fetchStarted = true;
        if (statusStarted) {
          bothStartedSimultaneously = true;
          resolveStatus();
          resolveFetch();
        }
        await fetchDeferred;
        return new Response(JSON.stringify({ first_published: '2026-06-01T00:00:00Z' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }),
    );

    const job: ExtractedJob = {
      platform: 'greenhouse',
      url: 'https://boards.greenhouse.io/acme/jobs/777777',
      title: 'Concurrency Engineer',
      company: 'Acme',
      description: 'Test parallel warmup and ATS fetch.',
      atsBoardToken: 'acme',
      atsJobId: '777777',
      extractedAt: Date.now(),
    };

    const res = await handleBackgroundMessage({ type: 'SCORE_JOB', job });
    expect(res.ok).toBe(true);
    expect(statusStarted).toBe(true);
    expect(fetchStarted).toBe(true);
    expect(bothStartedSimultaneously).toBe(true);
  });
});
