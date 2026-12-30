import type {
  FeatureStat,
  FeatureVector,
  MetaModelHead,
  MetaModelSpec,
  ReasonAttribution,
  RiskTier,
} from './types';

export const DEFAULT_META_MODEL: MetaModelSpec = {
  version: '1.0.0',
  model_name: 'ghost-job-detector-v1',
  is_placeholder: true,
  max_length: 512,
  head_tokens: 256,
  tail_tokens: 256,
  temperature: { scam: 1.0, ghost: 1.0 },
  scam_head: {
    intercept: -1.6,
    weights: {
      text_scam_logit: 1.0,
      has_compensation: -0.2,
      description_len_log: -0.1,
      has_company_logo: -0.1,
      remote_flag: 0.1,
      urgent_language_score: 1.8,
      free_email_domain: 1.4,
    },
    platt_a: 1.0,
    platt_b: 0.0,
  },
  ghost_head: {
    intercept: -1.2,
    weights: {
      text_ghost_logit: 1.0,
      days_open_log: 0.65,
      repost_signal: 1.1,
      ats_missing: 1.5,
      has_compensation: -0.4,
      boilerplate_ratio: 0.7,
      description_len_log: -0.1,
    },
    platt_a: 1.0,
    platt_b: 0.0,
  },
  feature_stats: {
    days_open_log: { mean: 2.5, std: 1.2 },
    description_len_log: { mean: 7.0, std: 0.9 },
    boilerplate_ratio: { mean: 0.25, std: 0.2 },
  },
  thresholds: { low: 0.35, high: 0.65 },
};

export interface TextLogits {
  scam: number;
  ghost: number;
}

export interface ScoreContext {
  modelMode?: 'onnx' | 'heuristic_fallback';
  daysOpen?: number;
  descriptionLength?: number;
  compensationText?: string;
}

export interface MetaScoreOutput {
  ghostScore: number;
  scamScore: number;
  overallScore: number;
  ghostTier: RiskTier;
  scamTier: RiskTier;
  overallTier: RiskTier;
  reasons: ReasonAttribution[];
}

export function sigmoid(x: number): number {
  if (!Number.isFinite(x)) return x > 0 ? 1 : 0;
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function standardize(
  name: string,
  value: number,
  stats: Record<string, FeatureStat>,
): number {
  const stat = stats[name];
  if (!stat || !Number.isFinite(stat.std) || stat.std <= 0) {
    return value;
  }
  return (value - stat.mean) / stat.std;
}

export function getRiskTier(
  score: number,
  thresholds: { low: number; high: number },
): RiskTier {
  if (score >= thresholds.high) return 'high';
  if (score >= thresholds.low) return 'medium';
  return 'low';
}

function describeFeature(
  feature: string,
  rawValue: number,
  direction: 'increases_risk' | 'decreases_risk',
  context?: ScoreContext,
): { label: string; detail: string } {
  switch (feature) {
    case 'text_scam_logit':
      return {
        label: 'Language scam signal',
        detail:
          direction === 'increases_risk'
            ? 'Text encoder detected phrasing associated with fraudulent listings'
            : 'Text encoder phrasing resembles standard recruiting posts',
      };
    case 'text_ghost_logit':
      return {
        label: 'Language ghost signal',
        detail:
          direction === 'increases_risk'
            ? 'Text encoder detected phrasing typical of evergreen or inactive roles'
            : 'Text encoder phrasing reflects a concrete, active requisition',
      };
    case 'days_open_log': {
      const approxDays =
        context?.daysOpen !== undefined
          ? Math.round(context.daysOpen)
          : Math.max(0, Math.round(Math.expm1(rawValue)));
      return {
        label: 'Posting age',
        detail:
          direction === 'increases_risk'
            ? `Open ~${approxDays} days (stale requisition signal)`
            : `Recently posted (~${approxDays} days open)`,
      };
    }
    case 'repost_signal':
      return {
        label: 'Reposted listing',
        detail:
          rawValue > 0
            ? 'Posting appears to have been reposted'
            : 'No repost indicator detected',
      };
    case 'ats_missing':
      return {
        label: 'ATS verification failed',
        detail:
          rawValue > 0
            ? 'ATS posting no longer active on public board API'
            : 'Posting active or ATS check not required',
      };
    case 'has_compensation':
      if (rawValue > 0) {
        if (direction === 'increases_risk') {
          return {
            label: 'Compensation pattern',
            detail: context?.compensationText
              ? `Listed compensation (${context.compensationText}) slightly elevated risk under learned model weights`
              : 'Listed compensation slightly elevated risk under learned model weights',
          };
        }
        return {
          label: 'Salary disclosed',
          detail: context?.compensationText
            ? `Compensation listed (${context.compensationText})`
            : 'Pay range or compensation explicitly listed',
        };
      }
      return {
        label: 'No salary disclosed',
        detail:
          direction === 'decreases_risk'
            ? 'No compensation listed'
            : 'Missing compensation range increases uncertainty',
      };
    case 'boilerplate_ratio': {
      const pct = Math.round(rawValue * 100);
      return {
        label: 'Boilerplate density',
        detail:
          direction === 'increases_risk'
            ? `High filler/repeated phrasing (${pct}% boilerplate score)`
            : `Specific role details with low boilerplate (${pct}%)`,
      };
    }
    case 'urgent_language_score': {
      const pct = Math.round(rawValue * 100);
      return {
        label: 'Urgent / scam phrasing',
        detail:
          rawValue > 0
            ? `Detected urgency or payment-red-flag language (${pct}% cue intensity)`
            : 'No urgent/scam phrasing cues detected',
      };
    }
    case 'free_email_domain':
      return {
        label: 'Free email contact',
        detail:
          rawValue > 0
            ? 'Free webmail contact address detected in posting'
            : 'No personal webmail contact detected',
      };
    case 'has_company_logo':
      return {
        label: rawValue > 0 ? 'Company logo present' : 'No company logo',
        detail:
          rawValue > 0
            ? 'Verified brand logo rendered on job header'
            : 'Company logo missing from listing header',
      };
    case 'remote_flag':
      return {
        label: rawValue > 0 ? 'Remote role' : 'On-site / hybrid',
        detail:
          rawValue > 0
            ? 'Remote listings carry slightly higher baseline scam exposure'
            : 'Location-anchored listing',
      };
    case 'description_len_log': {
      const len =
        context?.descriptionLength !== undefined
          ? context.descriptionLength
          : Math.max(0, Math.round(Math.expm1(rawValue)));
      return {
        label: 'Description detail',
        detail:
          direction === 'increases_risk'
            ? `Brief description (${len} chars) lacks role specifics`
            : `Detailed description (${len} chars)`,
      };
    }
    default:
      return {
        label: feature.replace(/_/g, ' '),
        detail: `Raw value: ${rawValue.toFixed(2)}`,
      };
  }
}

function evaluateHead(
  head: 'ghost' | 'scam',
  headSpec: MetaModelHead,
  values: Record<string, number>,
  stats: Record<string, FeatureStat>,
  context?: ScoreContext,
): { probability: number; attributions: ReasonAttribution[] } {
  let linearSum = headSpec.intercept;
  const attributions: ReasonAttribution[] = [];
  const isHeuristic = context?.modelMode === 'heuristic_fallback';

  for (const [feature, weight] of Object.entries(headSpec.weights)) {
    const rawValue = values[feature] ?? 0;
    const xUsed = standardize(feature, rawValue, stats);
    const contribution = weight * xUsed;
    linearSum += contribution;

    if (isHeuristic && (feature === 'text_scam_logit' || feature === 'text_ghost_logit') && rawValue === 0) {
      continue;
    }

    if (Math.abs(contribution) < 1e-6) {
      continue;
    }

    // Ignore neutral zeroed binary flags unless they actively contributed
    if (
      rawValue === 0 &&
      (feature === 'repost_signal' ||
        feature === 'ats_missing' ||
        feature === 'free_email_domain' ||
        feature === 'urgent_language_score' ||
        feature === 'has_compensation' ||
        feature === 'has_company_logo' ||
        feature === 'remote_flag')
    ) {
      continue;
    }

    const direction: 'increases_risk' | 'decreases_risk' =
      contribution >= 0 ? 'increases_risk' : 'decreases_risk';
    const { label, detail } = describeFeature(feature, rawValue, direction, context);

    attributions.push({
      feature,
      head,
      label,
      detail,
      contribution,
      direction,
      rawValue,
    });
  }

  const calibratedLogit = headSpec.platt_a * linearSum + headSpec.platt_b;
  const probability = Math.min(1, Math.max(0, sigmoid(calibratedLogit)));
  return { probability, attributions };
}

export function scoreWithMetaModel(
  spec: MetaModelSpec,
  features: FeatureVector,
  textLogits: TextLogits,
  context?: ScoreContext,
): MetaScoreOutput {
  const safeTempScam = spec.temperature.scam > 0 ? spec.temperature.scam : 1.0;
  const safeTempGhost = spec.temperature.ghost > 0 ? spec.temperature.ghost : 1.0;

  const values: Record<string, number> = {
    ...features,
    text_scam_logit: textLogits.scam / safeTempScam,
    text_ghost_logit: textLogits.ghost / safeTempGhost,
  };

  const scamEval = evaluateHead('scam', spec.scam_head, values, spec.feature_stats, context);
  const ghostEval = evaluateHead('ghost', spec.ghost_head, values, spec.feature_stats, context);

  const allReasons = [...ghostEval.attributions, ...scamEval.attributions];
  // Sort by absolute impact, breaking ties by favoring risk-increasing signals
  allReasons.sort((a, b) => {
    const diff = Math.abs(b.contribution) - Math.abs(a.contribution);
    if (Math.abs(diff) > 1e-9) return diff;
    return a.direction === 'increases_risk' ? -1 : 1;
  });

  // Deduplicate by feature keeping the strongest head attribution for clarity
  const seen = new Set<string>();
  const topReasons: ReasonAttribution[] = [];
  for (const reason of allReasons) {
    if (seen.has(reason.feature)) continue;
    seen.add(reason.feature);
    topReasons.push(reason);
    if (topReasons.length >= 3) break;
  }

  const overallScore = Math.max(ghostEval.probability, scamEval.probability);
  const { thresholds } = spec;

  return {
    ghostScore: ghostEval.probability,
    scamScore: scamEval.probability,
    overallScore,
    ghostTier: getRiskTier(ghostEval.probability, thresholds),
    scamTier: getRiskTier(scamEval.probability, thresholds),
    overallTier: getRiskTier(overallScore, thresholds),
    reasons: topReasons,
  };
}
