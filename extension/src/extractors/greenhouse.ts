import type { ExtractedJob } from '../types';
import {
  detectCompensation,
  detectRemote,
  detectRepostSignal,
  parseJsonLdJobPosting,
  parseRelativeDaysOpen,
  queryFirstText,
} from './utils';

const GREENHOUSE_JOB_ID_RE = /^\d+$/;

export function parseGreenhouseIds(url: string): {
  atsBoardToken?: string;
  atsJobId?: string;
} {
  try {
    const parsed = new URL(url);
    const segments = parsed.pathname.split('/').filter(Boolean);
    const rawQueryJobId = parsed.searchParams.get('gh_jid') ?? undefined;
    const validQueryJobId =
      rawQueryJobId && GREENHOUSE_JOB_ID_RE.test(rawQueryJobId) ? rawQueryJobId : undefined;

    // Embedded variant: /embed/job_app?for={boardToken}&token={jobId}
    if (segments[0] === 'embed' && segments[1] === 'job_app') {
      const boardToken = parsed.searchParams.get('for') ?? undefined;
      const rawToken = parsed.searchParams.get('token') ?? undefined;
      const validToken = rawToken && GREENHOUSE_JOB_ID_RE.test(rawToken) ? rawToken : undefined;
      return {
        atsBoardToken: boardToken,
        atsJobId: validToken ?? validQueryJobId,
      };
    }

    // boards.greenhouse.io/{token}/jobs/{id} or job-boards.greenhouse.io/{token}/jobs/{id}
    const jobsIdx = segments.indexOf('jobs');
    if (jobsIdx >= 1 && segments[jobsIdx + 1]) {
      const candidateId = segments[jobsIdx + 1]!;
      return {
        atsBoardToken: segments[jobsIdx - 1],
        atsJobId: GREENHOUSE_JOB_ID_RE.test(candidateId) ? candidateId : undefined,
      };
    }

    // Embedded / query-param variant: /{token}?gh_jid={id}
    if (segments[0] && validQueryJobId) {
      return {
        atsBoardToken: segments[0],
        atsJobId: validQueryJobId,
      };
    }

    return {
      atsBoardToken: segments[0],
      atsJobId: validQueryJobId,
    };
  } catch {
    return {};
  }
}

export function extractGreenhouseJob(doc: Document, url: string): ExtractedJob | null {
  const { atsBoardToken, atsJobId } = parseGreenhouseIds(url);
  if (!atsJobId) {
    return null;
  }

  const jsonLd = parseJsonLdJobPosting(doc);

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
