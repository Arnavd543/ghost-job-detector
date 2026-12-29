import type { ExtractedJob } from '../types';
import {
  detectCompensation,
  detectRemote,
  detectRepostSignal,
  parseJsonLdJobPosting,
  parseRelativeDaysOpen,
  queryFirstText,
} from './utils';

export function parseGreenhouseIds(url: string): {
  atsBoardToken?: string;
  atsJobId?: string;
} {
  try {
    const parsed = new URL(url);
    const segments = parsed.pathname.split('/').filter(Boolean);
    const queryJobId = parsed.searchParams.get('gh_jid') ?? undefined;

    // boards.greenhouse.io/{token}/jobs/{id} or job-boards.greenhouse.io/{token}/jobs/{id}
    const jobsIdx = segments.indexOf('jobs');
    if (jobsIdx >= 1 && segments[jobsIdx + 1]) {
      return {
        atsBoardToken: segments[jobsIdx - 1],
        atsJobId: segments[jobsIdx + 1],
      };
    }

    // Embedded / query-param variant: /{token}?gh_jid={id}
    if (segments[0] && queryJobId) {
      return {
        atsBoardToken: segments[0],
        atsJobId: queryJobId,
      };
    }

    return {
      atsBoardToken: segments[0],
      atsJobId: queryJobId,
    };
  } catch {
    return {};
  }
}

export function extractGreenhouseJob(doc: Document, url: string): ExtractedJob | null {
  const jsonLd = parseJsonLdJobPosting(doc);
  const { atsBoardToken, atsJobId } = parseGreenhouseIds(url);

  const title =
    queryFirstText(doc, [
      '#header .app-title',
      '.job__title h1',
      '.job__title',
      '.job__header h1',
      'h1.section-header',
      'h1',
    ]) ||
    jsonLd?.title ||
    '';

  let company =
    queryFirstText(doc, [
      '#header .company-name',
      '.company-name',
      '.job__header .company',
    ]) ||
    jsonLd?.company ||
    '';

  company = company.replace(/^at\s+/i, '').trim();
  if (!company && atsBoardToken) {
    company = atsBoardToken;
  }

  const location =
    queryFirstText(doc, [
      '#header .location',
      '.job__location',
      '.job__header .location',
    ]) ||
    jsonLd?.location ||
    undefined;

  const description =
    queryFirstText(doc, [
      '#content',
      '.job__description',
      '[class*="job-post-content"]',
      'main',
    ]) ||
    jsonLd?.description ||
    '';

  if (!title && description.length < 40) {
    return null;
  }

  const compResult = detectCompensation(description);
  const hasCompensation = compResult.hasCompensation || jsonLd?.hasCompensation === true;
  const daysOpen = parseRelativeDaysOpen(jsonLd?.postedAt);
  const hasCompanyLogo = Boolean(
    doc.querySelector('#header img, .company-logo img, .job__header img'),
  );
  const remoteFlag =
    jsonLd?.remoteFlag === true || detectRemote(`${title} ${location ?? ''} ${description}`);
  const reposted = detectRepostSignal(description);

  return {
    platform: 'greenhouse',
    url,
    title: title || 'Untitled Greenhouse Posting',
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
