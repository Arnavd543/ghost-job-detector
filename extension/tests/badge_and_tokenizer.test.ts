import { beforeEach, describe, expect, it } from 'vitest';
import { RiskBadgeController } from '../src/ui/badge';
import type { ScoreResult } from '../src/types';
import { WordPieceTokenizer } from '../src/wordpiece';

function makeSampleResult(): ScoreResult {
  return {
    ghostScore: 0.72,
    scamScore: 0.28,
    overallScore: 0.72,
    ghostTier: 'high',
    scamTier: 'low',
    overallTier: 'high',
    backend: 'heuristic',
    modelMode: 'heuristic_fallback',
    isPlaceholderModel: true,
    modelVersion: '1.0.0',
    latencyMs: 12.4,
    cacheHit: false,
    atsVerification: {
      status: 'missing',
      platform: 'greenhouse',
      checkedAt: Date.now(),
    },
    notice: 'Placeholder fallback scorer active.',
    reasons: [
      {
        feature: 'ats_missing',
        head: 'ghost',
        label: 'ATS verification failed',
        detail: 'Posting no longer active on public board API',
        contribution: 1.5,
        direction: 'increases_risk',
        rawValue: 1,
      },
      {
        feature: 'days_open_log',
        head: 'ghost',
        label: 'Posting age',
        detail: 'Open ~120 days (stale requisition signal)',
        contribution: 1.2,
        direction: 'increases_risk',
        rawValue: Math.log1p(120),
      },
    ],
    contentHash: 'abc123',
    scoredAt: Date.now(),
  };
}

describe('Shadow DOM RiskBadgeController', () => {
  beforeEach(() => {
    document.getElementById('ghost-job-detector-root')?.remove();
  });

  it('mounts shadow root, renders scores/meta/notice/ATS, toggles reasons, updates without duplicates, and dismisses', () => {
    const badge = new RiskBadgeController();
    badge.showScore(makeSampleResult());

    const roots = document.querySelectorAll('#ghost-job-detector-root');
    expect(roots.length).toBe(1);
    const shadow = roots[0]!.shadowRoot;
    expect(shadow).not.toBeNull();

    const text = shadow!.textContent ?? '';
    expect(text).toContain('72%');
    expect(text).toContain('28%');
    expect(text).toContain('High');
    expect(text).toContain('Low');
    expect(text).toContain('Heuristic');
    expect(text).toContain('12 ms');
    expect(text).toContain('Placeholder fallback scorer active.');
    expect(text).toContain('ATS Missing');
    expect(shadow!.querySelector('.reasons')).toBeNull();

    // Expand reasons
    const toggle = shadow!.querySelector('.toggle-row') as HTMLButtonElement;
    expect(toggle).not.toBeNull();
    toggle.click();
    expect(shadow!.querySelector('.reasons')).not.toBeNull();
    expect(shadow!.textContent).toContain('ATS verification failed');
    expect(shadow!.textContent).toContain('Posting age');

    // Re-render does not duplicate root
    badge.showScore({ ...makeSampleResult(), ghostScore: 0.15, ghostTier: 'low', cacheHit: true });
    expect(document.querySelectorAll('#ghost-job-detector-root').length).toBe(1);
    expect(shadow!.textContent).toContain('15%');
    expect(shadow!.textContent).toContain('Cached');

    // Dismiss removes cleanly
    const dismissBtn = shadow!.querySelector('button[aria-label="Dismiss badge"]') as HTMLButtonElement;
    dismissBtn.click();
    expect(document.getElementById('ghost-job-detector-root')).toBeNull();
  });

  it('prevents resurrection on same posting A after dismiss, but renders fresh for posting B', () => {
    const badge = new RiskBadgeController();
    const urlA = 'https://boards.greenhouse.io/acme/jobs/111';
    const urlB = 'https://boards.greenhouse.io/acme/jobs/222';

    const scoreA: ScoreResult = {
      ...makeSampleResult(),
      contentHash: 'hashA',
      jobMeta: { platform: 'greenhouse', title: 'Role A', company: 'Acme', url: urlA },
    };
    const scoreB: ScoreResult = {
      ...makeSampleResult(),
      contentHash: 'hashB',
      ghostScore: 0.12,
      ghostTier: 'low',
      jobMeta: { platform: 'greenhouse', title: 'Role B', company: 'Acme', url: urlB },
    };

    badge.showScore(scoreA);
    expect(document.getElementById('ghost-job-detector-root')).not.toBeNull();

    badge.dismiss();
    expect(document.getElementById('ghost-job-detector-root')).toBeNull();

    // Must NOT resurrect for posting A
    badge.showScore(scoreA);
    expect(document.getElementById('ghost-job-detector-root')).toBeNull();
    badge.showLoading('Loading A...', urlA);
    expect(document.getElementById('ghost-job-detector-root')).toBeNull();
    badge.showError('Error A', urlA);
    expect(document.getElementById('ghost-job-detector-root')).toBeNull();

    // Calling showScore for posting B renders fresh
    badge.showScore(scoreB);
    const root = document.getElementById('ghost-job-detector-root');
    expect(root).not.toBeNull();
    expect(root!.shadowRoot?.textContent).toContain('12%');
  });
});

describe('WordPieceTokenizer compatibility smoke test', () => {
  it('constructs WordPieceTokenizer from minimal WordPiece JSON and returns number[] from encode()', () => {
    const tokenizerJson = {
      normalizer: { type: 'Lowercase' },
      added_tokens: [
        { id: 0, content: '[PAD]', special: true },
        { id: 1, content: '[UNK]', special: true },
        { id: 2, content: '[CLS]', special: true },
        { id: 3, content: '[SEP]', special: true },
      ],
      post_processor: {
        special_tokens: {
          '[CLS]': { ids: [2], tokens: ['[CLS]'] },
          '[SEP]': { ids: [3], tokens: ['[SEP]'] },
        },
      },
      model: {
        type: 'WordPiece',
        unk_token: '[UNK]',
        continuing_subword_prefix: '##',
        max_input_chars_per_word: 100,
        vocab: {
          '[PAD]': 0,
          '[UNK]': 1,
          '[CLS]': 2,
          '[SEP]': 3,
          senior: 4,
          engineer: 5,
          remote: 6,
        },
      },
    };

    const tokenizer = new WordPieceTokenizer(tokenizerJson);
    const ids = tokenizer.encode('Senior Engineer remote', { add_special_tokens: true });
    expect(Array.isArray(ids)).toBe(true);
    expect(ids).toEqual([2, 4, 5, 6, 3]);
    expect(tokenizer.clsTokenId).toBe(2);
    expect(tokenizer.sepTokenId).toBe(3);
    expect(tokenizer.padTokenId).toBe(0);
    expect(tokenizer.unkTokenId).toBe(1);
  });
});
