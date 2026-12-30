import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { sha256Hex } from '../src/hash';
import type { ScoreResult } from '../src/types';

function makeScore(url: string, title = 'Senior Engineer'): ScoreResult {
  return {
    ghostScore: 0.42,
    scamScore: 0.11,
    overallScore: 0.42,
    ghostTier: 'medium',
    scamTier: 'low',
    overallTier: 'medium',
    backend: 'wasm',
    modelMode: 'onnx',
    isPlaceholderModel: false,
    modelVersion: '1.0.0',
    latencyMs: 25,
    cacheHit: true,
    reasons: [],
    contentHash: 'deadbeef',
    scoredAt: Date.now(),
    jobMeta: { platform: 'greenhouse', title, company: 'Acme', url },
  };
}

describe('hash.ts SHA-256 contract', () => {
  it('matches known SHA-256 vector for "abc"', async () => {
    const digest = await sha256Hex('abc');
    expect(digest).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  });

  it('throws when crypto.subtle is unavailable (no FNV-1a fallback)', async () => {
    const originalCrypto = globalThis.crypto;
    Object.defineProperty(globalThis, 'crypto', {
      value: {},
      configurable: true,
    });
    try {
      await expect(sha256Hex('hello')).rejects.toThrow(/crypto\.subtle|SHA-256/i);
    } finally {
      Object.defineProperty(globalThis, 'crypto', {
        value: originalCrypto,
        configurable: true,
      });
    }
  });
});

describe('offscreen.ts message listener guards', () => {
  beforeEach(() => {
    vi.resetModules();
  });

  it('returns false and does not throw for null, undefined, or empty object messages', async () => {
    type ListenerFn = (
      msg: unknown,
      sender: unknown,
      sendResponse: (resp: unknown) => void,
    ) => boolean;
    let capturedListener: ListenerFn | null = null;

    vi.stubGlobal('chrome', {
      runtime: {
        getURL: (p: string) => `chrome-extension://test-id/${p}`,
        onMessage: {
          addListener: vi.fn((fn: ListenerFn) => {
            capturedListener = fn;
          }),
        },
      },
    });

    await import('../src/offscreen');
    expect(capturedListener).not.toBeNull();

    const sendResponse = vi.fn();
    expect(capturedListener!(null, {}, sendResponse)).toBe(false);
    expect(capturedListener!(undefined, {}, sendResponse)).toBe(false);
    expect(capturedListener!({}, {}, sendResponse)).toBe(false);
    expect(sendResponse).not.toHaveBeenCalled();
  });
});

describe('popup.ts URL matching guard', () => {
  beforeEach(() => {
    vi.resetModules();
    document.body.innerHTML = `
      <span id="runtime-pill"></span>
      <div id="current-result"></div>
      <form id="manual-form">
        <input id="manual-title" />
        <textarea id="manual-text"></textarea>
        <button id="analyze-btn" type="submit">Analyze</button>
      </form>
      <button id="clear-cache-btn" type="button">Clear Cache</button>
      <div id="manual-error" class="hidden"></div>
      <div id="manual-result" class="hidden"></div>
    `;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('shows empty state when active tab URL differs from jobMeta.url', async () => {
    vi.stubGlobal('chrome', {
      tabs: {
        query: vi.fn().mockResolvedValue([
          { id: 1, url: 'https://boards.greenhouse.io/other/jobs/999' },
        ]),
      },
      runtime: {
        sendMessage: vi.fn(async (msg: { type: string }) => {
          if (msg.type === 'GET_RUNTIME_STATUS') {
            return {
              ok: true,
              data: { backend: 'wasm', isPlaceholderModel: false },
            };
          }
          if (msg.type === 'GET_LAST_SCORE') {
            return {
              ok: true,
              data: makeScore('https://boards.greenhouse.io/acme/jobs/123', 'Stale Role'),
            };
          }
          return { ok: true, data: null };
        }),
      },
    });

    await import('../src/popup/popup');
    document.dispatchEvent(new Event('DOMContentLoaded'));
    await new Promise((r) => setTimeout(r, 20));

    const el = document.getElementById('current-result')!;
    expect(el.textContent).toContain('No scored posting for this tab yet');
    expect(el.textContent).not.toContain('Stale Role');
  });

  it('renders score when active tab URL matches jobMeta.url ignoring hash fragment', async () => {
    vi.stubGlobal('chrome', {
      tabs: {
        query: vi.fn().mockResolvedValue([
          { id: 1, url: 'https://boards.greenhouse.io/acme/jobs/123#apply-section' },
        ]),
      },
      runtime: {
        sendMessage: vi.fn(async (msg: { type: string }) => {
          if (msg.type === 'GET_RUNTIME_STATUS') {
            return {
              ok: true,
              data: { backend: 'wasm', isPlaceholderModel: false },
            };
          }
          if (msg.type === 'GET_LAST_SCORE') {
            return {
              ok: true,
              data: makeScore('https://boards.greenhouse.io/acme/jobs/123#top', 'Fresh Role'),
            };
          }
          return { ok: true, data: null };
        }),
      },
    });

    await import('../src/popup/popup');
    document.dispatchEvent(new Event('DOMContentLoaded'));
    await new Promise((r) => setTimeout(r, 20));

    const el = document.getElementById('current-result')!;
    expect(el.textContent).toContain('Fresh Role');
    expect(el.textContent).toContain('42%');
  });
});

describe('content.ts rapid navigation & CLEAR_TAB_SCORE behavior', () => {
  const registeredObservers: MutationObserver[] = [];
  const registeredPopstate: EventListenerOrEventListenerObject[] = [];
  const OriginalMO = globalThis.MutationObserver;
  const origAddEvent = window.addEventListener.bind(window);

  beforeEach(() => {
    vi.resetModules();
    vi.useFakeTimers();
    document.getElementById('ghost-job-detector-root')?.remove();
    document.body.innerHTML = '';

    globalThis.MutationObserver = class extends OriginalMO {
      constructor(cb: MutationCallback) {
        super(cb);
        registeredObservers.push(this);
      }
    } as typeof MutationObserver;

    vi.spyOn(window, 'addEventListener').mockImplementation(((type: string, listener: EventListenerOrEventListenerObject, options?: boolean | AddEventListenerOptions) => {
      if (type === 'popstate') {
        registeredPopstate.push(listener);
      }
      return origAddEvent(type, listener, options);
    }) as typeof window.addEventListener);
  });

  afterEach(() => {
    for (const obs of registeredObservers.splice(0)) {
      obs.disconnect();
    }
    for (const listener of registeredPopstate.splice(0)) {
      window.removeEventListener('popstate', listener);
    }
    globalThis.MutationObserver = OriginalMO;
    vi.useRealTimers();
    vi.restoreAllMocks();
    window.history.replaceState({}, '', '/');
  });

  it('sends CLEAR_TAB_SCORE once when navigating to a non-job URL', async () => {
    window.history.replaceState({}, '', '/feed/');
    const sendMessage = vi.fn().mockResolvedValue({ ok: true, data: null });
    vi.stubGlobal('chrome', {
      runtime: { sendMessage },
    });

    await import('../src/content');
    await vi.advanceTimersByTimeAsync(300);

    const clearCalls = sendMessage.mock.calls.filter(
      (c) => (c[0] as { type?: string })?.type === 'CLEAR_TAB_SCORE',
    );
    expect(clearCalls).toHaveLength(1);
  });

  it('discards stale in-flight response and rescores latest posting when rapid update arrives', async () => {
    // Use greenhouse URL via history path? Note hostname in jsdom is localhost, so detectPlatform
    // returns null unless we stub URL or test on greenhouse-like location.
    // Let's check extractors/index.ts: detectPlatform parses window.location.href hostname.
    // Use Object.defineProperty to simulate boards.greenhouse.io cleanly in jsdom.
    const originalLocation = window.location;
    let fakeHref = 'https://boards.greenhouse.io/acme/jobs/111';
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: {
        ...originalLocation,
        get href() {
          return fakeHref;
        },
      },
    });

    let resolveFirst!: (val: unknown) => void;
    let resolveSecond!: (val: unknown) => void;
    const scoreCalls: Array<{ title: string }> = [];

    const sendMessage = vi.fn((msg: { type: string; job?: { title: string; url: string } }) => {
      if (msg.type === 'SCORE_JOB' && msg.job) {
        scoreCalls.push({ title: msg.job.title });
        if (scoreCalls.length === 1) {
          return new Promise((r) => {
            resolveFirst = r;
          });
        }
        return new Promise((r) => {
          resolveSecond = r;
        });
      }
      return Promise.resolve({ ok: true, data: null });
    });

    vi.stubGlobal('chrome', { runtime: { sendMessage } });

    document.body.innerHTML = `
      <div id="header"><h1 class="app-title">First Role</h1></div>
      <div id="content"><p>First description with plenty of details for the extractor.</p></div>
    `;

    try {
      await import('../src/content');
      await vi.advanceTimersByTimeAsync(250);
      expect(scoreCalls).toHaveLength(1);
      expect(scoreCalls[0]?.title).toBe('First Role');

      // Rapid navigation to posting B before posting A resolves
      fakeHref = 'https://boards.greenhouse.io/acme/jobs/222';
      document.body.innerHTML = `
        <div id="header"><h1 class="app-title">Second Role</h1></div>
        <div id="content"><p>Second description with plenty of details for the extractor.</p></div>
      `;
      window.dispatchEvent(new Event('popstate'));
      await vi.advanceTimersByTimeAsync(500);

      // Posting A resolves stale -> MUST be discarded, and pendingRescore triggers posting B
      resolveFirst({
        ok: true,
        data: {
          ...makeScore('https://boards.greenhouse.io/acme/jobs/111', 'First Role'),
          ghostScore: 0.99,
          ghostTier: 'high',
        },
      });
      await vi.advanceTimersByTimeAsync(100);

      // Stale 99% MUST NOT appear in badge
      const midRoot = document.getElementById('ghost-job-detector-root');
      expect(midRoot?.shadowRoot?.textContent ?? '').not.toContain('99%');

      // Second call must have fired for Second Role
      expect(scoreCalls).toHaveLength(2);
      expect(scoreCalls[1]?.title).toBe('Second Role');

      resolveSecond({
        ok: true,
        data: {
          ...makeScore('https://boards.greenhouse.io/acme/jobs/222', 'Second Role'),
          ghostScore: 0.15,
          ghostTier: 'low',
        },
      });
      await vi.advanceTimersByTimeAsync(100);

      const finalRoot = document.getElementById('ghost-job-detector-root');
      expect(finalRoot?.shadowRoot?.textContent ?? '').toContain('15%');
    } finally {
      Object.defineProperty(window, 'location', {
        configurable: true,
        value: originalLocation,
      });
    }
  });
});
