import { describe, expect, it } from 'vitest';
import {
  buildHeadTailText,
  computeBoilerplateRatio,
  computeUrgentLanguageScore,
  createManualJob,
  detectCompensation,
  detectFreeEmailDomain,
  detectPlatform,
  extractFeatures,
  extractJobFromDocument,
  htmlToCleanText,
  NEUTRAL_DAYS_OPEN_LOG,
  parseRelativeDaysOpen,
  truncateHeadTailTokenIds,
} from '../src/extractors/index';
import { parseGreenhouseIds } from '../src/extractors/greenhouse';
import { parseLeverIds } from '../src/extractors/lever';
import { parseAshbyIds } from '../src/extractors/ashby';
import type { ExtractedJob } from '../src/types';

function makeDoc(html: string): Document {
  return new DOMParser().parseFromString(html, 'text/html');
}

describe('detectPlatform', () => {
  it('detects supported job platforms and rejects unsupported URLs', () => {
    expect(detectPlatform('https://www.linkedin.com/jobs/view/123456789/')).toBe('linkedin');
    expect(detectPlatform('https://boards.greenhouse.io/acme/jobs/123456')).toBe('greenhouse');
    expect(detectPlatform('https://job-boards.greenhouse.io/acme/jobs/654321')).toBe('greenhouse');
    expect(detectPlatform('https://jobs.lever.co/acme/abcd-1234-efgh')).toBe('lever');
    expect(detectPlatform('https://jobs.ashbyhq.com/acme/job-uuid-123')).toBe('ashby');
    expect(detectPlatform('https://www.linkedin.com/feed/')).toBeNull();
    expect(detectPlatform('https://example.com/careers')).toBeNull();
    expect(detectPlatform('not-a-url')).toBeNull();
  });
});

describe('platform extractors', () => {
  it('extracts LinkedIn unified top card fixture with repost, salary, logo, and remote cues', () => {
    const html = `
      <!doctype html>
      <html>
        <body>
          <div class="job-details-jobs-unified-top-card__container--two-pane">
            <img class="artdeco-entity-image" src="https://media.licdn.com/logo.png" alt="Acme Corp" />
            <div class="job-details-jobs-unified-top-card__job-title">
              <h1>Senior TypeScript Engineer 🚀</h1>
            </div>
            <div class="job-details-jobs-unified-top-card__company-name">
              <a href="/company/acme">Acme Corp</a>
            </div>
            <div class="job-details-jobs-unified-top-card__primary-description-container">
              <span class="job-details-jobs-unified-top-card__bullet">San Francisco, CA (Remote)</span>
              <span class="tvm__text">Reposted 2 weeks ago</span>
            </div>
            <div class="job-details-jobs-unified-top-card__job-insight">
              $160,000 - $200,000/yr · Full-time
            </div>
          </div>
          <div id="job-details">
            <p>Build reliable distributed browser extensions and ML pipelines &amp; tooling.</p>
            <ul>
              <li>5+ years of TypeScript experience</li>
              <li>Work remotely across US time zones</li>
            </ul>
          </div>
        </body>
      </html>
    `;
    const doc = makeDoc(html);
    const job = extractJobFromDocument(doc, 'https://www.linkedin.com/jobs/view/987654/');
    expect(job).not.toBeNull();
    expect(job?.platform).toBe('linkedin');
    expect(job?.title).toBe('Senior TypeScript Engineer 🚀');
    expect(job?.company).toBe('Acme Corp');
    expect(job?.location).toContain('San Francisco, CA');
    expect(job?.hasCompanyLogo).toBe(true);
    expect(job?.reposted).toBe(true);
    expect(job?.daysOpen).toBe(14);
    expect(job?.hasCompensation).toBe(true);
    expect(job?.compensationText).toContain('$160,000 - $200,000');
    expect(job?.remoteFlag).toBe(true);
    expect(job?.description).toContain('distributed browser extensions');
    expect(job?.description).toContain('& tooling');
  });

  it('extracts classic Greenhouse DOM (boards.greenhouse.io)', () => {
    const html = `
      <div id="header">
        <img src="/logo.png" alt="Acme logo" />
        <h1 class="app-title">Staff Frontend Engineer</h1>
        <span class="company-name">at Acme Robotics</span>
        <div class="location">New York, NY</div>
      </div>
      <div id="content">
        <p>Join our robotics UI team. Base salary: $180,000 - $220,000.</p>
      </div>
    `;
    const url = 'https://boards.greenhouse.io/acme/jobs/123456';
    const job = extractJobFromDocument(makeDoc(html), url);
    expect(job).not.toBeNull();
    expect(job?.platform).toBe('greenhouse');
    expect(job?.title).toBe('Staff Frontend Engineer');
    expect(job?.company).toBe('Acme Robotics');
    expect(job?.location).toBe('New York, NY');
    expect(job?.atsBoardToken).toBe('acme');
    expect(job?.atsJobId).toBe('123456');
    expect(job?.hasCompanyLogo).toBe(true);
    expect(job?.hasCompensation).toBe(true);
    expect(job?.remoteFlag).toBe(false);
  });

  it('extracts modern Greenhouse DOM (job-boards.greenhouse.io) and ?gh_jid parsing', () => {
    const html = `
      <div class="job__header">
        <div class="job__title"><h1>Platform Engineer</h1></div>
        <div class="company-name">Acme Cloud</div>
        <div class="job__location">Remote - US</div>
      </div>
      <div class="job__description">
        <p>We are building next-gen cloud infrastructure with strong reliability standards.</p>
      </div>
    `;
    const url = 'https://job-boards.greenhouse.io/acme/jobs/654321';
    const job = extractJobFromDocument(makeDoc(html), url);
    expect(job).not.toBeNull();
    expect(job?.platform).toBe('greenhouse');
    expect(job?.title).toBe('Platform Engineer');
    expect(job?.company).toBe('Acme Cloud');
    expect(job?.location).toBe('Remote - US');
    expect(job?.atsBoardToken).toBe('acme');
    expect(job?.atsJobId).toBe('654321');
    expect(job?.hasCompensation).toBe(false);
    expect(job?.remoteFlag).toBe(true);
    expect(job?.hasCompanyLogo).toBe(false);

    expect(parseGreenhouseIds('https://boards.greenhouse.io/acme?gh_jid=999')).toEqual({
      atsBoardToken: 'acme',
      atsJobId: '999',
    });

    expect(
      parseGreenhouseIds('https://boards.greenhouse.io/embed/job_app?for=acme&token=123456'),
    ).toEqual({
      atsBoardToken: 'acme',
      atsJobId: '123456',
    });
  });

  it('falls back to JSON-LD JobPosting on Greenhouse when DOM selectors are absent', () => {
    const jsonLd = {
      '@context': 'https://schema.org',
      '@type': 'JobPosting',
      title: 'ML Systems Engineer',
      datePosted: '2026-01-01',
      description: '<p>Deploy quantized models in production browsers.</p>',
      jobLocationType: 'TELECOMMUTE',
      hiringOrganization: { '@type': 'Organization', name: 'Acme AI' },
      baseSalary: {
        '@type': 'MonetaryAmount',
        currency: 'USD',
        value: { minValue: 190000, maxValue: 240000 },
      },
      jobLocation: {
        '@type': 'Place',
        address: { addressLocality: 'Austin', addressRegion: 'TX', addressCountry: 'US' },
      },
    };
    const html = `<script type="application/ld+json">${JSON.stringify(jsonLd)}</script>`;
    const job = extractJobFromDocument(
      makeDoc(html),
      'https://job-boards.greenhouse.io/acmeai/jobs/777',
    );
    expect(job).not.toBeNull();
    expect(job?.title).toBe('ML Systems Engineer');
    expect(job?.company).toBe('Acme AI');
    expect(job?.location).toBe('Austin, TX, US');
    expect(job?.postedAt).toBe('2026-01-01');
    expect(job?.hasCompensation).toBe(true);
    expect(job?.compensationText).toBe('USD 190000 - 240000');
    expect(job?.remoteFlag).toBe(true);
  });

  it('extracts Lever posting DOM with categories, compensation, and remote cues', () => {
    const html = `
      <div class="main-header-logo"><img src="/lever-logo.png" alt="Acme Labs logo" /></div>
      <div class="posting-headline"><h2>Backend Engineer</h2></div>
      <div class="posting-categories">
        <span class="location">Seattle, WA / Remote</span>
        <span class="sort-by-time">Full-time</span>
      </div>
      <div data-qa="job-description">
        <p>Design low-latency APIs and data stores. Compensation range: $150,000 - $185,000.</p>
      </div>
      <div class="section-wrapper">
        <div class="section">Requirements: Go, PostgreSQL, Kubernetes.</div>
      </div>
    `;
    const url = 'https://jobs.lever.co/acme/11111111-2222-4333-8444-555555555555';
    const job = extractJobFromDocument(makeDoc(html), url);
    expect(job).not.toBeNull();
    expect(job?.platform).toBe('lever');
    expect(job?.title).toBe('Backend Engineer');
    expect(job?.company).toBe('Acme Labs');
    expect(job?.atsBoardToken).toBe('acme');
    expect(job?.atsJobId).toBe('11111111-2222-4333-8444-555555555555');
    expect(job?.hasCompanyLogo).toBe(true);
    expect(job?.hasCompensation).toBe(true);
    expect(job?.remoteFlag).toBe(true);
    expect(job?.description).toContain('Go, PostgreSQL, Kubernetes');

    expect(parseLeverIds('https://jobs.lever.co/acme/11111111-2222-4333-8444-555555555555/apply')).toEqual({
      atsBoardToken: 'acme',
      atsJobId: '11111111-2222-4333-8444-555555555555',
    });
  });

  it('extracts Ashby posting DOM and supports JSON-LD fallback', () => {
    const html = `
      <header><img src="/ashby-logo.png" alt="Acme logo" /></header>
      <main>
        <h1 class="ashby-jobTitle">Product Designer</h1>
        <div data-testid="location-info">San Francisco, CA</div>
        <div data-testid="compensation-info">$140,000 - $175,000</div>
        <div data-testid="job-description">Own end-to-end design systems for our developer tools.</div>
      </main>
    `;
    const url = 'https://jobs.ashbyhq.com/acme/aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee';
    const job = extractJobFromDocument(makeDoc(html), url);
    expect(job).not.toBeNull();
    expect(job?.platform).toBe('ashby');
    expect(job?.title).toBe('Product Designer');
    expect(job?.company).toBe('acme');
    expect(job?.location).toBe('San Francisco, CA');
    expect(job?.hasCompensation).toBe(true);
    expect(job?.compensationText).toContain('$140,000 - $175,000');
    expect(job?.hasCompanyLogo).toBe(true);
    expect(job?.atsBoardToken).toBe('acme');
    expect(job?.atsJobId).toBe('aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee');

    const jsonLdHtml = `
      <script type="application/ld+json">
        ${JSON.stringify({
          '@type': 'JobPosting',
          title: 'Security Engineer',
          description: '<p>Lead application security reviews across all services.</p>',
          hiringOrganization: { name: 'Acme Sec' },
        })}
      </script>
    `;
    const fallbackJob = extractJobFromDocument(
      makeDoc(jsonLdHtml),
      'https://jobs.ashbyhq.com/acmesec/bbbbbbbb-cccc-4ddd-8eee-ffffffffffff/application',
    );
    expect(fallbackJob?.title).toBe('Security Engineer');
    expect(fallbackJob?.company).toBe('Acme Sec');
    expect(
      parseAshbyIds('https://jobs.ashbyhq.com/acmesec/bbbbbbbb-cccc-4ddd-8eee-ffffffffffff/application'),
    ).toEqual({
      atsBoardToken: 'acmesec',
      atsJobId: 'bbbbbbbb-cccc-4ddd-8eee-ffffffffffff',
    });
  });

  it('returns null on empty/sparse DOM', () => {
    expect(extractJobFromDocument(makeDoc('<div>hello</div>'), 'https://jobs.lever.co/acme/123')).toBeNull();
  });
});

describe('HTML cleanup and parseRelativeDaysOpen', () => {
  it('strips scripts/styles and decodes HTML entities cleanly', () => {
    const cleaned = htmlToCleanText(
      '<style>.x{}</style><script>alert(1)</script><p>R&amp;D &lt;team&gt; &#39;A&#39; &quot;B&quot;&nbsp;C</p><li>Item &#x2022; 1</li>',
    );
    expect(cleaned).not.toContain('alert(1)');
    expect(cleaned).not.toContain('.x{}');
    expect(cleaned).toContain("R&D <team> 'A' \"B\" C");
    expect(cleaned).toContain('Item • 1');
  });

  it('decodes hex numeric entities including emoji and guards out-of-range code points', () => {
    const cleaned = htmlToCleanText(
      'Bullet &#x2022; Quote &#x27;it&#x2019;s&#x27; Launch &#x1F680; Bad &#x9999999; end',
    );
    expect(cleaned).toContain('Bullet •');
    expect(cleaned).toContain("Quote 'it’s'");
    expect(cleaned).toContain('Launch 🚀');
    expect(cleaned).not.toContain('&#x2022;');
    expect(cleaned).not.toContain('&#x1F680;');
    expect(cleaned).toContain('Bad');
    expect(cleaned).toContain('end');
  });

  it('parses relative, reposted, ISO, and garbage dates accurately', () => {
    const now = Date.parse('2026-06-15T12:00:00Z');
    expect(parseRelativeDaysOpen('today', now)).toBe(0);
    expect(parseRelativeDaysOpen('yesterday', now)).toBe(1);
    expect(parseRelativeDaysOpen('3 days ago', now)).toBe(3);
    expect(parseRelativeDaysOpen('2 weeks ago', now)).toBe(14);
    expect(parseRelativeDaysOpen('3 months ago', now)).toBe(90);
    expect(parseRelativeDaysOpen('30+ days ago', now)).toBe(30);
    expect(parseRelativeDaysOpen('Reposted 1 month ago', now)).toBe(30);
    expect(parseRelativeDaysOpen('2026-06-05', now)).toBeCloseTo(10.5, 0);
    expect(parseRelativeDaysOpen('', now)).toBeUndefined();
    expect(parseRelativeDaysOpen(null, now)).toBeUndefined();
    expect(parseRelativeDaysOpen('garbage text 12345', now)).toBeUndefined();
  });

  it('rejects false-positive age phrases in parseRelativeDaysOpen and parses valid posting ages', () => {
    const now = Date.parse('2026-10-15T12:00:00Z');
    // Must return undefined
    expect(parseRelativeDaysOpen('5+ years experience', now)).toBeUndefined();
    expect(parseRelativeDaysOpen('first 90 days', now)).toBeUndefined();
    expect(parseRelativeDaysOpen('2 weeks notice', now)).toBeUndefined();
    expect(parseRelativeDaysOpen('6 months contract', now)).toBeUndefined();
    expect(parseRelativeDaysOpen('Join us today!', now)).toBeUndefined();
    expect(parseRelativeDaysOpen('Apply today', now)).toBeUndefined();
    expect(parseRelativeDaysOpen('founded yesterday', now)).toBeUndefined();

    // Must parse
    expect(parseRelativeDaysOpen('Posted 3 days ago', now)).toBe(3);
    expect(parseRelativeDaysOpen('Reposted 2 weeks ago', now)).toBe(14);
    expect(parseRelativeDaysOpen('listed today', now)).toBe(0);
    expect(parseRelativeDaysOpen('updated yesterday', now)).toBe(1);
    expect(parseRelativeDaysOpen('30+ days ago', now)).toBe(30);
    expect(parseRelativeDaysOpen('2026-10-01', now)).toBeCloseTo(14.5, 0);
  });

  it('detectCompensation matches real pay ranges, rejects funding mentions, and rejects typo range separators', () => {
    expect(detectCompensation('Pay: $1,200/week').hasCompensation).toBe(true);
    expect(detectCompensation('Salary: $120,000 - $160,000/yr').hasCompensation).toBe(true);
    expect(detectCompensation('Comp: $140k to $180k').hasCompensation).toBe(true);
    expect(detectCompensation('Rate: $65/hr').hasCompensation).toBe(true);

    expect(detectCompensation('Backed by $150M Series B funding')).toEqual({ hasCompensation: false });
    expect(detectCompensation('Company achieved $50B valuation')).toEqual({ hasCompensation: false });
    expect(detectCompensation('We just closed $10 million funding')).toEqual({ hasCompensation: false });
    expect(detectCompensation('Growing past $12M ARR')).toEqual({ hasCompensation: false });
    expect(detectCompensation('Raised $150M')).toEqual({ hasCompensation: false });

    const typoOt = detectCompensation('$100,000 ot $120,000');
    expect(typoOt.compensationText).not.toContain('120,000');
    const typoT = detectCompensation('$100,000 t $120,000');
    expect(typoT.compensationText).not.toContain('120,000');
  });

  it('htmlToCleanText does not inject synthetic "- " prefixes for list items', () => {
    const cleaned = htmlToCleanText('<ul><li>Item 1</li><li>Item 2</li></ul>');
    expect(cleaned).not.toContain('- ');
    expect(cleaned).toBe('Item 1\n\nItem 2');
  });
});

describe('extractFeatures', () => {
  const baseJob: ExtractedJob = {
    platform: 'greenhouse',
    url: 'https://boards.greenhouse.io/acme/jobs/123',
    title: 'Software Engineer',
    company: 'Acme',
    description: 'Build scalable TypeScript services and React applications for enterprise customers.',
    extractedAt: Date.now(),
  };

  it('handles explicit vs unknown days_open_log default', () => {
    const withDays = extractFeatures({ ...baseJob, daysOpen: 10 });
    expect(withDays.days_open_log).toBeCloseTo(Math.log1p(10), 6);

    const unknownDays = extractFeatures({ ...baseJob, daysOpen: undefined });
    expect(unknownDays.days_open_log).toBe(NEUTRAL_DAYS_OPEN_LOG);

    // Live ATS postedAt populates days_open_log when job.daysOpen is undefined
    const postedIso = new Date(Date.now() - 20 * 86_400_000).toISOString();
    const fromAts = extractFeatures(
      { ...baseJob, daysOpen: undefined },
      { status: 'active', postedAt: postedIso, checkedAt: Date.now() },
    );
    expect(fromAts.days_open_log).toBeCloseTo(Math.log1p(20), 1);

    // Does NOT overwrite explicit job.daysOpen when defined
    const explicitWins = extractFeatures(
      { ...baseJob, daysOpen: 5 },
      { status: 'active', postedAt: postedIso, checkedAt: Date.now() },
    );
    expect(explicitWins.days_open_log).toBeCloseTo(Math.log1p(5), 6);
  });

  it('computes compensation, logo, remote, description length, and repost signals', () => {
    const feats = extractFeatures({
      ...baseJob,
      hasCompensation: true,
      hasCompanyLogo: true,
      remoteFlag: true,
      reposted: true,
    });
    expect(feats.has_compensation).toBe(1);
    expect(feats.has_company_logo).toBe(1);
    expect(feats.remote_flag).toBe(1);
    expect(feats.repost_signal).toBe(1);
    expect(feats.description_len_log).toBeCloseTo(Math.log1p(baseJob.description.length), 6);
  });

  it('scores urgent_language_score higher for scam copy and bounds [0, 1]', () => {
    const scamScore = computeUrgentLanguageScore(
      'Urgently hiring! Apply immediately via Telegram or WhatsApp. Wire transfer processing fee required, guaranteed income!',
    );
    const legitScore = computeUrgentLanguageScore(
      'We are looking for a distributed systems engineer to work on PostgreSQL replication.',
    );
    expect(scamScore).toBeGreaterThan(legitScore);
    expect(scamScore).toBeGreaterThanOrEqual(0);
    expect(scamScore).toBeLessThanOrEqual(1);
    expect(legitScore).toBe(0);
  });

  it('detects free webmail domains and ignores corporate domains', () => {
    expect(detectFreeEmailDomain('Send resume to hr@gmail.com')).toBe(1);
    expect(detectFreeEmailDomain('Contact recruiter@yahoo.com today')).toBe(1);
    expect(detectFreeEmailDomain('DM jobs@protonmail.com')).toBe(1);
    expect(detectFreeEmailDomain('Apply via careers@acme.com')).toBe(0);
  });

  it('scores boilerplate_ratio higher for repetitive filler text and bounds [0, 1]', () => {
    const boilerplate = [
      'We are an equal opportunity employer committed to a fast-paced environment.',
      'We are an equal opportunity employer committed to a fast-paced environment.',
      'You will wear many hats and be a self-starter rockstar guru.',
      'Competitive salary and benefits with other duties as assigned.',
      'We accept applications on an ongoing basis for our evergreen talent pool.',
    ].join(' ');
    const concrete =
      'Implement WebGPU kernels in Rust for ONNX inference. Debug shader compilation failures on Apple Silicon.';
    const bpScore = computeBoilerplateRatio(boilerplate);
    const concreteScore = computeBoilerplateRatio(concrete);
    expect(bpScore).toBeGreaterThan(concreteScore);
    expect(bpScore).toBeGreaterThanOrEqual(0);
    expect(bpScore).toBeLessThanOrEqual(1);
  });

  it('sets ats_missing=1 only when status === "missing"', () => {
    const now = Date.now();
    expect(extractFeatures(baseJob, { status: 'missing', checkedAt: now }).ats_missing).toBe(1);
    expect(extractFeatures(baseJob, { status: 'active', checkedAt: now }).ats_missing).toBe(0);
    expect(extractFeatures(baseJob, { status: 'unknown', checkedAt: now }).ats_missing).toBe(0);
    expect(extractFeatures(baseJob, { status: 'error', checkedAt: now }).ats_missing).toBe(0);
    expect(extractFeatures(baseJob, { status: 'skipped', checkedAt: now }).ats_missing).toBe(0);
    expect(extractFeatures(baseJob).ats_missing).toBe(0);
  });
});

describe('head+tail truncation and manual job builder', () => {
  it('buildHeadTailText preserves both beginning and end of >8000 char description', () => {
    const headMarker = 'BEGINNING_ROLE_SUMMARY_MARKER';
    const tailMarker = 'FOOTER_CONTACT_scam@gmail.com_MARKER';
    const middle = 'x'.repeat(9000);
    const truncated = buildHeadTailText(
      'Senior Engineer',
      `${headMarker} ${middle} ${tailMarker}`,
      'Acme',
      4000,
    );
    expect(truncated.length).toBeLessThanOrEqual(4000);
    expect(truncated).toContain(headMarker);
    expect(truncated).toContain(tailMarker);
    expect(truncated).toContain('...');
  });

  it('truncateHeadTailTokenIds keeps <= maxLength, head+tail, and CLS/SEP tokens', () => {
    const shortIds = [101, 1, 2, 3, 102];
    expect(truncateHeadTailTokenIds(shortIds, 512, 256, 256, { clsTokenId: 101, sepTokenId: 102 })).toEqual(shortIds);

    const content = Array.from({ length: 1000 }, (_, i) => i + 10);
    const longIds = [101, ...content, 102];
    const out = truncateHeadTailTokenIds(longIds, 512, 256, 256, { clsTokenId: 101, sepTokenId: 102 });
    expect(out.length).toBeLessThanOrEqual(512);
    expect(out[0]).toBe(101);
    expect(out[out.length - 1]).toBe(102);
    expect(out[1]).toBe(10);
    expect(out[out.length - 2]).toBe(1009);

    // Without special token IDs, keeps exact first 256 + last 256
    const plainLong = Array.from({ length: 900 }, (_, i) => i);
    const plainOut = truncateHeadTailTokenIds(plainLong, 512, 256, 256);
    expect(plainOut.length).toBe(512);
    expect(plainOut.slice(0, 256)).toEqual(plainLong.slice(0, 256));
    expect(plainOut.slice(256)).toEqual(plainLong.slice(900 - 256));
  });

  it('createManualJob builds a valid manual ExtractedJob with detected signals', () => {
    const job = createManualJob(
      'Reposted 2 weeks ago. Remote role paying $120,000 - $150,000.',
      'QA Engineer',
      'Acme Inc',
    );
    expect(job.platform).toBe('manual');
    expect(job.url).toBe('manual://popup-input');
    expect(job.title).toBe('QA Engineer');
    expect(job.company).toBe('Acme Inc');
    expect(job.reposted).toBe(true);
    expect(job.daysOpen).toBeUndefined();
    expect(job.hasCompensation).toBe(true);
    expect(job.remoteFlag).toBe(true);
    expect(job.hasCompanyLogo).toBe(false);

    const jobWithPosted = createManualJob('Posted 5 days ago. Requires 5+ years experience.');
    expect(jobWithPosted.daysOpen).toBeUndefined();
  });
});
