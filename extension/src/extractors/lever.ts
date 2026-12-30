import type { ExtractedJob } from '../types';
import {
  detectCompensation,
  detectRemote,
  detectRepostSignal,
  getElementCleanText,
  parseJsonLdJobPosting,
  parseRelativeDaysOpen,
  queryFirstText,
} from './utils';

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function parseLeverIds(url: string): {
  atsBoardToken?: string;
  atsJobId?: string;
} {
  try {
    const parsed = new URL(url);
    const segments = parsed.pathname.split('/').filter(Boolean);
    // jobs.lever.co/{site}/{postingId} (may have trailing /apply)
    if (segments.length >= 2) {
      const candidateId = segments[1]!;
      return {
        atsBoardToken: segments[0],
        atsJobId: UUID_RE.test(candidateId) ? candidateId : undefined,
      };
    }
    return {
      atsBoardToken: segments[0],
    };
  } catch {
    return {};
  }
}

export function extractLeverJob(doc: Document, url: string): ExtractedJob | null {
  const { atsBoardToken, atsJobId } = parseLeverIds(url);
  if (!atsJobId) {
    return null;
  }

  const jsonLd = parseJsonLdJobPosting(doc);

  const title =
    queryFirstText(doc, ['.posting-headline h2', '.posting-headline h1', 'h1', 'h2']) ||
    jsonLd?.title ||
    '';

  const companyImgAlt = doc.querySelector('.main-header-logo img')?.getAttribute('alt')?.trim() ?? '';
  const company =
    (companyImgAlt ? companyImgAlt.replace(/\s+logo$/i, '') : '') ||
    jsonLd?.company ||
    atsBoardToken ||
    '';

  const location =
    queryFirstText(doc, ['.posting-categories .location', '.posting-categories .sort-by-time']) ||
    jsonLd?.location ||
    undefined;

  const sections = Array.from(
    doc.querySelectorAll('[data-qa="job-description"], .section-wrapper .section'),
  );
  let description = '';
  if (sections.length > 0) {
    description = sections
      .map((el) => getElementCleanText(el))
      .filter((t) => t.length > 0)
      .join('\n\n');
  }
  if (!description) {
    description = jsonLd?.description || '';
  }

  if (!title && description.length < 40) {
    return null;
  }

  const categoriesText = queryFirstText(doc, ['.posting-categories']);
  const compResult = detectCompensation(description);
  const hasCompensation = compResult.hasCompensation || jsonLd?.hasCompensation === true;
  const daysOpen = parseRelativeDaysOpen(jsonLd?.postedAt);
  const hasCompanyLogo = Boolean(doc.querySelector('.main-header-logo img'));
  const remoteFlag =
    jsonLd?.remoteFlag === true ||
    detectRemote(`${title} ${location ?? ''} ${categoriesText} ${description}`);
  const reposted = detectRepostSignal(description);

  return {
    platform: 'lever',
    url,
    title: title || 'Untitled Lever Posting',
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
