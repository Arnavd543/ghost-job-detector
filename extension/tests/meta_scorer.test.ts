import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { extractFeatures } from '../src/extractors/features';
import {
  DEFAULT_META_MODEL,
  getRiskTier,
  scoreWithMetaModel,
  sigmoid,
  standardize,
} from '../src/meta_scorer';
import type { ExtractedJob, FeatureVector, MetaModelSpec } from '../src/types';

function loadRealMetaModel(): MetaModelSpec {
  const path = resolve(process.cwd(), 'public/models/meta_model.json');
  return JSON.parse(readFileSync(path, 'utf-8')) as MetaModelSpec;
}

const cleanFeatures: FeatureVector = {
  days_open_log: Math.log1p(2),
  has_compensation: 1,
  description_len_log: Math.log1p(2000),
  has_company_logo: 1,
  remote_flag: 0,
  urgent_language_score: 0,
  free_email_domain: 0,
  boilerplate_ratio: 0.05,
  repost_signal: 0,
  ats_missing: 0,
};

describe('meta_model.json schema compliance', () => {
  it('loads real public/models/meta_model.json matching expected contract', () => {
    const spec = loadRealMetaModel();
    expect(spec.is_placeholder).toBe(false);
    expect(typeof spec.version).toBe('string');
    expect(spec.max_length).toBe(512);
    expect(spec.head_tokens).toBe(256);
    expect(spec.tail_tokens).toBe(256);
    expect(spec.temperature.scam).toBeGreaterThan(0);
    expect(spec.temperature.ghost).toBeGreaterThan(0);
    expect(spec.scam_head.weights.text_scam_logit).toBeGreaterThan(0);
    expect(spec.scam_head.weights.has_compensation).toBeLessThanOrEqual(0);
    expect(spec.ghost_head.weights.text_ghost_logit).toBeGreaterThan(0);
    expect(spec.ghost_head.weights.has_compensation).toBeLessThanOrEqual(0);
    expect(spec.ghost_head.weights.days_open_log).toBeGreaterThan(0);
    expect(spec.ghost_head.weights.repost_signal).toBeGreaterThan(0);
    expect(spec.ghost_head.weights.ats_missing).toBeGreaterThan(0);
    expect(spec.thresholds.low).toBeLessThan(spec.thresholds.high);
    expect(spec.version).toBe(DEFAULT_META_MODEL.version);
  });
});

describe('calibration math', () => {
  it('handles selective standardization and zero-std guard', () => {
    const stats = { days_open_log: { mean: 2.5, std: 1.2 }, zero_std: { mean: 3, std: 0 } };
    expect(standardize('days_open_log', 3.7, stats)).toBeCloseTo(1.0, 6);
    expect(standardize('zero_std', 4.2, stats)).toBe(4.2);
    expect(standardize('unlisted_feature', 0.8, stats)).toBe(0.8);
  });

  it('applies temperature scaling and Platt scaling accurately', () => {
    const minimalSpec: MetaModelSpec = {
      version: 'test',
      model_name: 'test',
      max_length: 512,
      head_tokens: 256,
      tail_tokens: 256,
      temperature: { scam: 2.0, ghost: 4.0 },
      scam_head: {
        intercept: 0.1,
        weights: { text_scam_logit: 1.0 },
        platt_a: 1.5,
        platt_b: -0.2,
      },
      ghost_head: {
        intercept: 0.0,
        weights: { text_ghost_logit: 1.0, days_open_log: 0.5 },
        platt_a: 0.8,
        platt_b: 0.3,
      },
      feature_stats: {
        days_open_log: { mean: 2.0, std: 2.0 },
      },
      thresholds: { low: 0.35, high: 0.65 },
    };

    const features: FeatureVector = { ...cleanFeatures, days_open_log: 4.0 };
    const result = scoreWithMetaModel(minimalSpec, features, { scam: 2.0, ghost: 4.0 });

    const expectedScam = sigmoid(1.5 * (0.1 + 2.0 / 2.0) - 0.2);
    const expectedGhost = sigmoid(0.8 * (0.0 + 4.0 / 4.0 + 0.5 * ((4.0 - 2.0) / 2.0)) + 0.3);
    expect(result.scamScore).toBeCloseTo(expectedScam, 6);
    expect(result.ghostScore).toBeCloseTo(expectedGhost, 6);
    expect(result.overallScore).toBeCloseTo(Math.max(expectedScam, expectedGhost), 6);
  });

  it('maps risk tiers according to thresholds', () => {
    const t = { low: 0.35, high: 0.65 };
    expect(getRiskTier(0.1, t)).toBe('low');
    expect(getRiskTier(0.349, t)).toBe('low');
    expect(getRiskTier(0.35, t)).toBe('medium');
    expect(getRiskTier(0.649, t)).toBe('medium');
    expect(getRiskTier(0.65, t)).toBe('high');
    expect(getRiskTier(0.95, t)).toBe('high');
  });
});

describe('monotonicity invariants', () => {
  const realSpec = loadRealMetaModel();
  const priorSpec = DEFAULT_META_MODEL;

  it('real meta_model: repost_signal and ats_missing strictly increase ghost risk', () => {
    const fresh = scoreWithMetaModel(realSpec, cleanFeatures, { scam: 0, ghost: 0 });
    const stale = scoreWithMetaModel(
      realSpec,
      {
        ...cleanFeatures,
        repost_signal: 1,
        ats_missing: 1,
      },
      { scam: 0, ghost: 0 },
    );
    expect(stale.ghostScore).toBeGreaterThan(fresh.ghostScore);
  });

  it('real meta_model: daysOpen=180 strictly exceeds daysOpen=3 and unknown daysOpen is neutral', () => {
    const baseJob: ExtractedJob = {
      platform: 'greenhouse',
      url: 'https://boards.greenhouse.io/acme/jobs/1',
      title: 'Backend Engineer',
      company: 'Acme',
      description: 'Build reliable distributed APIs and databases for production workloads.',
      extractedAt: Date.now(),
    };
    const meanDaysOpenLog = realSpec.feature_stats.days_open_log!.mean;

    const fresh = scoreWithMetaModel(
      realSpec,
      extractFeatures({ ...baseJob, daysOpen: 3 }, undefined, {
        defaultDaysOpenLog: meanDaysOpenLog,
      }),
      { scam: 0, ghost: 0 },
    );
    const stale = scoreWithMetaModel(
      realSpec,
      extractFeatures({ ...baseJob, daysOpen: 180 }, undefined, {
        defaultDaysOpenLog: meanDaysOpenLog,
      }),
      { scam: 0, ghost: 0 },
    );
    expect(stale.ghostScore).toBeGreaterThan(fresh.ghostScore);

    const unknownFeatures = extractFeatures({ ...baseJob, daysOpen: undefined }, undefined, {
      defaultDaysOpenLog: meanDaysOpenLog,
    });
    expect(unknownFeatures.days_open_log).toBe(meanDaysOpenLog);
    const unknownScored = scoreWithMetaModel(realSpec, unknownFeatures, { scam: 0, ghost: 0 });
    const zeroWeightSpec: MetaModelSpec = {
      ...realSpec,
      ghost_head: {
        ...realSpec.ghost_head,
        weights: { ...realSpec.ghost_head.weights, days_open_log: 0 },
      },
    };
    const zeroWeightScored = scoreWithMetaModel(zeroWeightSpec, unknownFeatures, {
      scam: 0,
      ghost: 0,
    });
    expect(Math.abs(unknownScored.ghostScore - zeroWeightScored.ghostScore)).toBeLessThan(1e-12);
    expect(unknownScored.reasons.some((r) => r.feature === 'days_open_log')).toBe(false);
  });

  it('real meta_model: increasing text logits strictly increases both risk scores', () => {
    const base = scoreWithMetaModel(realSpec, cleanFeatures, { scam: 0, ghost: 0 });
    const higher = scoreWithMetaModel(realSpec, cleanFeatures, { scam: 2.0, ghost: 2.0 });
    expect(higher.scamScore).toBeGreaterThan(base.scamScore);
    expect(higher.ghostScore).toBeGreaterThan(base.ghostScore);
  });

  it('DEFAULT_META_MODEL: stale repost with missing ATS strictly increases ghost risk', () => {
    const fresh = scoreWithMetaModel(priorSpec, cleanFeatures, { scam: 0, ghost: 0 });
    const stale = scoreWithMetaModel(
      priorSpec,
      {
        ...cleanFeatures,
        days_open_log: Math.log1p(180),
        repost_signal: 1,
        ats_missing: 1,
      },
      { scam: 0, ghost: 0 },
    );
    expect(stale.ghostScore).toBeGreaterThan(fresh.ghostScore);
  });

  it('DEFAULT_META_MODEL: adding has_compensation=1 strictly decreases both ghost and scam risk', () => {
    const withoutComp = scoreWithMetaModel(
      priorSpec,
      { ...cleanFeatures, has_compensation: 0 },
      { scam: 0, ghost: 0 },
    );
    const withComp = scoreWithMetaModel(
      priorSpec,
      { ...cleanFeatures, has_compensation: 1 },
      { scam: 0, ghost: 0 },
    );
    expect(withComp.ghostScore).toBeLessThan(withoutComp.ghostScore);
    expect(withComp.scamScore).toBeLessThan(withoutComp.scamScore);
  });

  it('DEFAULT_META_MODEL: scammy copy strictly increases scam risk over clean corporate posting', () => {
    const clean = scoreWithMetaModel(priorSpec, cleanFeatures, { scam: 0, ghost: 0 });
    const scammy = scoreWithMetaModel(
      priorSpec,
      { ...cleanFeatures, urgent_language_score: 0.9, free_email_domain: 1 },
      { scam: 0, ghost: 0 },
    );
    expect(scammy.scamScore).toBeGreaterThan(clean.scamScore);
  });

  it('DEFAULT_META_MODEL: increasing text logits strictly increases risk scores', () => {
    const base = scoreWithMetaModel(priorSpec, cleanFeatures, { scam: 0, ghost: 0 });
    const higher = scoreWithMetaModel(priorSpec, cleanFeatures, { scam: 2.0, ghost: 2.0 });
    expect(higher.scamScore).toBeGreaterThan(base.scamScore);
    expect(higher.ghostScore).toBeGreaterThan(base.ghostScore);
  });
});

describe('reason attribution', () => {
  const spec = DEFAULT_META_MODEL;

  it('returns at most 3 concrete reasons ranked by |contribution|, skipping zero text logits in heuristic mode', () => {
    const risky: FeatureVector = {
      days_open_log: Math.log1p(120),
      has_compensation: 1,
      description_len_log: Math.log1p(1500),
      has_company_logo: 1,
      remote_flag: 1,
      urgent_language_score: 0.75,
      free_email_domain: 1,
      boilerplate_ratio: 0.8,
      repost_signal: 1,
      ats_missing: 1,
    };
    const result = scoreWithMetaModel(
      spec,
      risky,
      { scam: 0, ghost: 0 },
      {
        modelMode: 'heuristic_fallback',
        daysOpen: 120,
        compensationText: '$120k - $150k',
      },
    );

    expect(result.reasons.length).toBeLessThanOrEqual(3);
    expect(result.reasons.length).toBe(3);

    for (let i = 1; i < result.reasons.length; i++) {
      expect(Math.abs(result.reasons[i - 1]!.contribution)).toBeGreaterThanOrEqual(
        Math.abs(result.reasons[i]!.contribution) - 1e-9,
      );
    }

    for (const reason of result.reasons) {
      expect(reason.feature).not.toBe('text_ghost_logit');
      expect(reason.feature).not.toBe('text_scam_logit');
      expect(reason.direction).toBe(reason.contribution >= 0 ? 'increases_risk' : 'decreases_risk');
      expect(reason.detail.length).toBeGreaterThan(5);
    }

    const features = result.reasons.map((r) => r.feature);
    expect(features).toContain('ats_missing');
    expect(features).toContain('free_email_domain');
  });

  it('includes concrete details for days open, salary, and free email', () => {
    const result = scoreWithMetaModel(
      spec,
      { ...cleanFeatures, days_open_log: Math.log1p(90), free_email_domain: 1, has_compensation: 1 },
      { scam: 0, ghost: 0 },
      { modelMode: 'heuristic_fallback', daysOpen: 90, compensationText: '$100k - $130k' },
    );
    const details = result.reasons.map((r) => r.detail).join(' | ');
    expect(details).toContain('webmail');
    expect(details).toContain('90 days');
  });

  it('never labels positive has_compensation weight as "Salary disclosed" increasing risk, and labels negative weight as "Salary disclosed" decreasing risk', () => {
    const baseSpec: MetaModelSpec = {
      version: 'test',
      model_name: 'test',
      max_length: 512,
      head_tokens: 256,
      tail_tokens: 256,
      temperature: { scam: 1.0, ghost: 1.0 },
      scam_head: {
        intercept: 0,
        weights: { has_compensation: 0.75 },
        platt_a: 1.0,
        platt_b: 0.0,
      },
      ghost_head: {
        intercept: 0,
        weights: {},
        platt_a: 1.0,
        platt_b: 0.0,
      },
      feature_stats: {},
      thresholds: { low: 0.35, high: 0.65 },
    };

    const posRes = scoreWithMetaModel(
      baseSpec,
      { ...cleanFeatures, has_compensation: 1 },
      { scam: 0, ghost: 0 },
      { compensationText: '$120k - $150k' },
    );
    const posComp = posRes.reasons.find((r) => r.feature === 'has_compensation');
    expect(posComp).toBeDefined();
    expect(posComp?.direction).toBe('increases_risk');
    expect(posComp?.label).not.toBe('Salary disclosed');

    const negSpec: MetaModelSpec = {
      ...baseSpec,
      scam_head: { ...baseSpec.scam_head, weights: { has_compensation: -0.75 } },
    };
    const negRes = scoreWithMetaModel(
      negSpec,
      { ...cleanFeatures, has_compensation: 1 },
      { scam: 0, ghost: 0 },
      { compensationText: '$120k - $150k' },
    );
    const negComp = negRes.reasons.find((r) => r.feature === 'has_compensation');
    expect(negComp).toBeDefined();
    expect(negComp?.direction).toBe('decreases_risk');
    expect(negComp?.label).toBe('Salary disclosed');
  });
});
