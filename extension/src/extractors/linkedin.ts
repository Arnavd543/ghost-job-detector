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

export function extractLinkedInJob(doc: Document, url: string): ExtractedJob | null {
  const jsonLd = parseJsonLdJobPosting(doc);

  const title =
    queryFirstText(doc, [
      '.job-details-jobs-unified-top-card__job-title h1',
      '.job-details-jobs-unified-top-card__job-title',
      '.jobs-unified-top-card__job-title',
      '.top-card-layout__title',
      'h1.t-24',
      'h1',
    ]) ||
    jsonLd?.title ||
    '';

  const company =
    queryFirstText(doc, [
      '.job-details-jobs-unified-top-card__company-name a',
      '.job-details-jobs-unified-top-card__company-name',
      '.jobs-unified-top-card__company-name a',
      '.jobs-unified-top-card__company-name',
      '.topcard__org-name-link',
      '.topcard__flavor',
    ]) ||
    jsonLd?.company ||
    '';

  const primaryMeta = queryFirstText(doc, [
    '.job-details-jobs-unified-top-card__primary-description-container',
    '.job-details-jobs-unified-top-card__tertiary-description-container',
    '.jobs-unified-top-card__primary-description',
    '.topcard__flavor-row',
    '.posted-time-ago__text',
  ]);

  const location =
    queryFirstText(doc, [
      '.job-details-jobs-unified-top-card__bullet',
      '.jobs-unified-top-card__bullet',
      '.topcard__flavor--bullet',
    ]) ||
    jsonLd?.location ||
    undefined;

  const description =
    queryFirstText(doc, [
      '.jobs-description__content .jobs-box__html-content',
      '.jobs-description-content__text',
      '#job-details',
      '.jobs-description__content',
      '.show-more-less-html__markup',
      '.description__text',
    ]) ||
    jsonLd?.description ||
    '';

  if (!title && description.length < 40) {
    return null;
  }

  const insightsEl = doc.querySelector(
    '.job-details-jobs-unified-top-card__job-insight, .job-details-preferences-and-skills, .compensation__salary, .salary',
  );
  const insightsText = getElementCleanText(insightsEl);

  const compResult = detectCompensation(`${insightsText}\n${description}`);
  const hasCompensation = compResult.hasCompensation || jsonLd?.hasCompensation === true;

  const postedElText = queryFirstText(doc, [
    '.posted-time-ago__text',
    '.job-details-jobs-unified-top-card__primary-description-container span.tvm__text',
    'span.jobs-unified-top-card__posted-date',
  ]);
  const metaForDate = `${postedElText} ${primaryMeta} ${jsonLd?.postedAt ?? ''}`;
  const daysOpen = parseRelativeDaysOpen(metaForDate);

  const logoImg = doc.querySelector(
    '.job-details-jobs-unified-top-card__container--two-pane img, .jobs-unified-top-card__company-logo img, .artdeco-entity-image, img.evi-image',
  );
  const hasCompanyLogo = Boolean(logoImg && logoImg.getAttribute('src'));

  const reposted = detectRepostSignal(`${postedElText} ${primaryMeta}`);
  const remoteFlag =
    jsonLd?.remoteFlag === true || detectRemote(`${title} ${location ?? ''} ${primaryMeta} ${description}`);

  return {
    platform: 'linkedin',
    url,
    title: title || 'Untitled LinkedIn Posting',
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
    extractedAt: Date.now(),
  };
}
