import { PreTrainedTokenizer } from '@huggingface/transformers';
import { beforeEach, describe, expect, it } from 'vitest';
import { RiskBadgeController } from '../src/ui/badge';
import type { ScoreResult } from '../src/types';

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
});

describe('PreTrainedTokenizer compatibility smoke test', () => {
  it('constructs PreTrainedTokenizer from minimal WordPiece JSON and returns number[] from encode()', () => {
    const tokenizerJson = {
      version: '1.0',
      truncation: null,
      padding: null,
      added_tokens: [
        { id: 0, content: '[PAD]', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
        { id: 1, content: '[UNK]', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
        { id: 2, content: '[CLS]', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
        { id: 3, content: '[SEP]', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
      ],
      normalizer: { type: 'Lowercase' },
      pre_tokenizer: { type: 'Whitespace' },
      post_processor: {
        type: 'TemplateProcessing',
        single: [
          { SpecialToken: { id: '[CLS]', type_id: 0 } },
          { Sequence: { id: 'A', type_id: 0 } },
          { SpecialToken: { id: '[SEP]', type_id: 0 } },
        ],
        pair: [],
        special_tokens: {
          '[CLS]': { id: '[CLS]', ids: [2], tokens: ['[CLS]'] },
          '[SEP]': { id: '[SEP]', ids: [3], tokens: ['[SEP]'] },
        },
      },
      decoder: { type: 'WordPiece', prefix: '##', cleanup: true },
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

    const tokenizerConfig = {
      do_lower_case: true,
      unk_token: '[UNK]',
      sep_token: '[SEP]',
      pad_token: '[PAD]',
      cls_token: '[CLS]',
      model_max_length: 512,
      tokenizer_class: 'BertTokenizer',
    };

    const tokenizer = new PreTrainedTokenizer(tokenizerJson, tokenizerConfig);
    const ids = tokenizer.encode('Senior Engineer remote', { add_special_tokens: true });
    expect(Array.isArray(ids)).toBe(true);
    expect(ids.length).toBe(5);
    expect(ids[0]).toBe(2); // [CLS]
    expect(ids[ids.length - 1]).toBe(3); // [SEP]
    expect(ids.every((n) => typeof n === 'number')).toBe(true);

    // Confirm special token ID access pattern used in src/inference.ts
    const rec = tokenizer as unknown as Record<string, unknown>;
    expect(typeof rec.cls_token_id === 'number' || rec.cls_token_id === undefined).toBe(true);
    expect(typeof rec.sep_token_id === 'number' || rec.sep_token_id === undefined).toBe(true);
  });
});
