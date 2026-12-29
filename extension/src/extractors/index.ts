import type { ExtractedJob, SupportedPlatform } from '../types';
import { extractAshbyJob } from './ashby';
import { extractGreenhouseJob } from './greenhouse';
import { extractLeverJob } from './lever';
import { extractLinkedInJob } from './linkedin';
import { detectCompensation, detectRemote, detectRepostSignal, parseRelativeDaysOpen } from './utils';

export function detectPlatform(url: string): SupportedPlatform | null {
  try {
    const { hostname, pathname } = new URL(url);
    const host = hostname.toLowerCase();
    if (host.endsWith('linkedin.com') && pathname.startsWith('/jobs')) {
      return 'linkedin';
    }
    if (host === 'boards.greenhouse.io' || host === 'job-boards.greenhouse.io') {
      return 'greenhouse';
    }
    if (host === 'jobs.lever.co') {
      return 'lever';
    }
    if (host === 'jobs.ashbyhq.com') {
      return 'ashby';
    }
    return null;
  } catch {
    return null;
  }
}

export function extractJobFromDocument(doc: Document, url: string): ExtractedJob | null {
  const platform = detectPlatform(url);
  switch (platform) {
    case 'linkedin':
      return extractLinkedInJob(doc, url);
    case 'greenhouse':
      return extractGreenhouseJob(doc, url);
    case 'lever':
      return extractLeverJob(doc, url);
    case 'ashby':
      return extractAshbyJob(doc, url);
    default:
      return null;
  }
}

export function createManualJob(
  text: string,
  title?: string,
  company?: string,
): ExtractedJob {
  const trimmed = text.trim();
  const comp = detectCompensation(trimmed);
  return {
    platform: 'manual',
    url: 'manual://popup-input',
    title: title?.trim() || 'Manual Job Description',
    company: company?.trim() || '',
    description: trimmed,
    daysOpen: parseRelativeDaysOpen(trimmed),
    reposted: detectRepostSignal(trimmed),
    hasCompensation: comp.hasCompensation,
    compensationText: comp.compensationText,
    hasCompanyLogo: false,
    remoteFlag: detectRemote(`${title ?? ''} ${trimmed}`),
    extractedAt: Date.now(),
  };
}

export {
  buildHeadTailText,
  computeBoilerplateRatio,
  computeUrgentLanguageScore,
  detectFreeEmailDomain,
  extractFeatures,
  NEUTRAL_DAYS_OPEN_LOG,
  truncateHeadTailTokenIds,
} from './features';
export {
  detectCompensation,
  detectRemote,
  detectRepostSignal,
  htmlToCleanText,
  normalizeWhitespace,
  parseRelativeDaysOpen,
} from './utils';
