import type { AtsVerification, ExtractedJob, FeatureVector } from '../types';
import {
  detectCompensation,
  detectRemote,
  detectRepostSignal,
  parseRelativeDaysOpen,
} from './utils';

const URGENCY_SCAM_PATTERNS: RegExp[] = [
  /\bwire\s+transfer\b/i,
  /\bwestern\s+union\b/i,
  /\btelegram\b/i,
  /\bwhatsapp\b/i,
  /\bprocessing\s+fee\b/i,
  /\bregistration\s+fee\b/i,
  /\bupfront\s+(?:fee|payment|deposit|cost)\b/i,
  /\bguaranteed\s+(?:income|pay|earnings|profit)\b/i,
  /\bno\s+experience\s+(?:required|needed|necessary)\b/i,
  /\bapply\s+immediately\b/i,
  /\burgent(?:ly)?\s+(?:hiring|need|opening)\b/i,
  /\bearn\s+\$?\d{2,4}(?:,\d{3})?\s*(?:\/|\s+per\s+|\s+a\s+)(?:day|week)\b/i,
  /\bcheck\s+cashing\b/i,
  /\b(?:cashier'?s?\s+check|buy\s+gift\s+cards|mystery\s+shopper)\b/i,
  /\b(?:crypto(?:currency)?|bitcoin|usdt)\b/i,
  /\b(?:ssn|social\s+security\s+number|bank\s+(?:account\s+)?details|routing\s+number)\b/i,
  /\b(?:quick|easy|fast)\s+(?:money|cash)\b/i,
  /\bact\s+now\b/i,
  /\blimited\s+spots?\s+(?:left|available)\b/i,
];

const FREE_EMAIL_DOMAIN_REGEX =
  /[a-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|protonmail|proton|icloud|aol|live|gmx)\.com\b/i;

const BOILERPLATE_PATTERNS: RegExp[] = [
  /\bequal\s+opportunity\s+employer\b/i,
  /\bfast-paced\s+environment\b/i,
  /\bwear\s+many\s+hats\b/i,
  /\bself-starter\b/i,
  /\brockstar\b|\bninja\b|\bguru\b/i,
  /\bcompetitive\s+(?:salary|compensation)\s+and\s+benefits\b/i,
  /\bother\s+duties\s+as\s+assigned\b/i,
  /\bpassionate\s+about\s+what\s+we\s+do\b/i,
  /\bcontinuous\s+pipeline\b|\bevergreen\b|\btalent\s+pool\b/i,
  /\bwe\s+accept\s+applications\s+on\s+an\s+ongoing\s+basis\b/i,
];

/** Default log1p(daysOpen) when posting age is unavailable (matches meta_model feature_stats mean). */
export const NEUTRAL_DAYS_OPEN_LOG = 2.5;

export function computeUrgentLanguageScore(text: string): number {
  if (!text) return 0;
  let hits = 0;
  for (const pattern of URGENCY_SCAM_PATTERNS) {
    if (pattern.test(text)) hits++;
  }
  if (hits === 0) return 0;
  // Saturates smoothly to 1.0 at 4+ distinct urgency/scam cues
  return Math.min(1, Math.round((hits / 4) * 1000) / 1000);
}

export function detectFreeEmailDomain(text: string): number {
  if (!text) return 0;
  return FREE_EMAIL_DOMAIN_REGEX.test(text) ? 1 : 0;
}

export function computeBoilerplateRatio(description: string): number {
  if (!description || description.trim().length === 0) return 0;

  const sentences = description
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim().toLowerCase().replace(/[^a-z0-9\s]/g, ''))
    .filter((s) => s.length >= 20);

  let duplicateRatio = 0;
  if (sentences.length > 0) {
    const seen = new Set<string>();
    let duplicates = 0;
    for (const sentence of sentences) {
      if (seen.has(sentence)) {
        duplicates++;
      } else {
        seen.add(sentence);
      }
    }
    duplicateRatio = duplicates / sentences.length;
  }

  let cueHits = 0;
  for (const pattern of BOILERPLATE_PATTERNS) {
    if (pattern.test(description)) cueHits++;
  }
  const cueRatio = Math.min(1, cueHits / 5);

  return Math.min(1, Math.round((duplicateRatio * 0.55 + cueRatio * 0.65) * 1000) / 1000);
}

export function extractFeatures(
  job: ExtractedJob,
  ats?: AtsVerification,
  options?: { defaultDaysOpenLog?: number },
): FeatureVector {
  const combinedText = `${job.title}\n${job.company}\n${job.location ?? ''}\n${job.description}`;
  const description = job.description ?? '';

  const resolvedDaysOpen = job.daysOpen ?? parseRelativeDaysOpen(ats?.postedAt);
  const daysOpenLog =
    typeof resolvedDaysOpen === 'number' &&
    Number.isFinite(resolvedDaysOpen) &&
    resolvedDaysOpen >= 0
      ? Math.log1p(resolvedDaysOpen)
      : (options?.defaultDaysOpenLog ?? NEUTRAL_DAYS_OPEN_LOG);

  const hasComp =
    job.hasCompensation === true ||
    ats?.hasCompensation === true ||
    detectCompensation(description).hasCompensation;

  const hasLogo = job.hasCompanyLogo === true ? 1 : 0;
  const remoteFlag =
    job.remoteFlag === true || detectRemote(`${job.location ?? ''} ${job.title} ${description}`)
      ? 1
      : 0;

  const repostSignal = job.reposted === true || detectRepostSignal(combinedText) ? 1 : 0;
  const atsMissing = ats?.status === 'missing' ? 1 : 0;

  return {
    days_open_log: daysOpenLog,
    has_compensation: hasComp ? 1 : 0,
    description_len_log: Math.log1p(Math.max(0, description.length)),
    has_company_logo: hasLogo,
    remote_flag: remoteFlag,
    urgent_language_score: computeUrgentLanguageScore(combinedText),
    free_email_domain: detectFreeEmailDomain(combinedText),
    boilerplate_ratio: computeBoilerplateRatio(description),
    repost_signal: repostSignal,
    ats_missing: atsMissing,
  };
}

/**
 * Formats job fields into compact model input text preserving both head and tail
 * when the raw description exceeds `maxChars`.
 */
export function buildHeadTailText(
  title: string,
  description: string,
  company: string,
  maxChars = 4000,
): string {
  const header = [title.trim(), company.trim()].filter(Boolean).join(' — ');
  const body = description.trim();
  const full = header ? `${header}\n\n${body}` : body;
  if (full.length <= maxChars) return full;
  const headLen = Math.floor(maxChars * 0.55);
  const tailLen = maxChars - headLen - 5;
  return `${full.slice(0, headLen)}\n...\n${full.slice(Math.max(headLen, full.length - tailLen))}`;
}

/**
 * Head + tail token-ID truncation preserving leading special token (e.g. CLS)
 * and trailing special token (e.g. SEP) when provided or detected.
 * Always returns an array of length <= `maxLength`.
 */
export function truncateHeadTailTokenIds(
  ids: number[],
  maxLength: number,
  headTokens: number,
  tailTokens: number,
  options?: { clsTokenId?: number; sepTokenId?: number },
): number[] {
  if (maxLength <= 0) return [];
  if (ids.length <= maxLength) return ids.slice();

  const hasCls =
    options?.clsTokenId !== undefined && ids[0] === options.clsTokenId;
  const hasSep =
    options?.sepTokenId !== undefined && ids[ids.length - 1] === options.sepTokenId;

  const first = hasCls ? [ids[0]!] : [];
  const last = hasSep ? [ids[ids.length - 1]!] : [];
  const contentStart = hasCls ? 1 : 0;
  const contentEnd = hasSep ? ids.length - 1 : ids.length;
  const content = ids.slice(contentStart, contentEnd);

  const budget = Math.max(0, maxLength - first.length - last.length);
  if (content.length <= budget) {
    return [...first, ...content, ...last];
  }

  let keepHead = Math.min(headTokens, budget);
  let keepTail = Math.min(tailTokens, budget - keepHead);

  // If headTokens + tailTokens > budget, reserve proportionally while keeping exact budget
  if (headTokens + tailTokens > budget && budget > 0) {
    keepHead = Math.floor((budget * headTokens) / (headTokens + tailTokens));
    keepTail = budget - keepHead;
  }

  // If headTokens + tailTokens < budget, allow filling remaining? No, honor max cap or split:
  const totalHead = Math.min(content.length, keepHead);
  const totalTail = Math.min(content.length - totalHead, keepTail);

  const headSlice = content.slice(0, totalHead);
  const tailSlice = totalTail > 0 ? content.slice(content.length - totalTail) : [];
  return [...first, ...headSlice, ...tailSlice, ...last];
}
