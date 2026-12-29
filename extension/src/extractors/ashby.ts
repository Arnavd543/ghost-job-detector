import type { ExtractedJob } from '../types';
import {
  detectCompensation,
  detectRemote,
  detectRepostSignal,
  parseJsonLdJobPosting,
  parseRelativeDaysOpen,
  queryFirstText,
} from './utils';

export function parseAshbyIds(url: string): {
  atsBoardToken?: string;
  atsJobId?: string;
} {
  try {
    const parsed = new URL(url);
    const segments = parsed.pathname.split('/').filter(Boolean);
    // jobs.ashbyhq.com/{org}/{jobId} (may have trailing /application)
    if (segments.length >= 2) {
      return {
        atsBoardToken: segments[0],
        atsJobId: segments[1],
      };
    }
    return {
      atsBoardToken: segments[0],
    };
  } catch {
    return {};
  }
}

export function extractAshbyJob(doc: Document, url: string): ExtractedJob | null {
  const jsonLd = parseJsonLdJobPosting(doc);
  const { atsBoardToken, atsJobId } = parseAshbyIds(url);

  const title =
    queryFirstText(doc, [
      'h1[class*="jobTitle"]',
      '[class*="jobTitle"]',
      'h1',
    ]) ||
    jsonLd?.title ||
    '';

  const company = jsonLd?.company || atsBoardToken || '';

  const location =
    queryFirstText(doc, [
      '[data-testid*="location"]',
      '[class*="location"]',
    ]) ||
    jsonLd?.location ||
    undefined;

  const compensationBlock = queryFirstText(doc, [
    '[data-testid*="compensation"]',
    '[class*="compensation"]',
  ]);

  const description =
    queryFirstText(doc, [
      '[data-testid*="description"]',
      '[class*="description"]',
      'main',
      'article',
    ]) ||
    jsonLd?.description ||
    '';

  if (!title && description.length < 40) {
    return null;
  }

  const compResult = detectCompensation(`${compensationBlock}\n${description}`);
  const hasCompensation = compResult.hasCompensation || jsonLd?.hasCompensation === true;
  const daysOpen = parseRelativeDaysOpen(jsonLd?.postedAt);
  const hasCompanyLogo = Boolean(
    doc.querySelector('header img, [class*="logo"] img, img[alt*="logo" i]'),
  );
  const remoteFlag =
    jsonLd?.remoteFlag === true || detectRemote(`${title} ${location ?? ''} ${description}`);
  const reposted = detectRepostSignal(description);

  return {
    platform: 'ashby',
    url,
    title: title || 'Untitled Ashby Posting',
    company,
    location,
    description,
    postedAt: jsonLd?.postedAt,
    daysOpen,
    reposted,
    hasCompensation,
    compensationText: compResult.compensationText ?? jsonLd?.compensationText,
    hasCompanyLogo,
    remoteFlag,
    atsBoardToken,
    atsJobId,
    extractedAt: Date.now(),
  };
}
