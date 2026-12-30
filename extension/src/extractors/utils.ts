export function htmlToCleanText(input: string | null | undefined): string {
  if (!input) return '';
  let text = input
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<noscript[\s\S]*?<\/noscript>/gi, ' ')
    .replace(/<\s*(br|\/p|\/div|\/li|\/h[1-6]|\/tr)\b[^>]*>/gi, '\n')
    .replace(/<\s*li\b[^>]*>/gi, '\n')
    .replace(/<[^>]+>/g, ' ');

  text = text
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&apos;/gi, "'")
    .replace(/&#(\d+);/g, (_m, dec: string) => {
      const code = Number.parseInt(dec, 10);
      return Number.isFinite(code) && code >= 0 && code <= 0x10ffff
        ? String.fromCodePoint(code)
        : ' ';
    })
    .replace(/&#x([0-9a-f]+);/gi, (_m, hex: string) => {
      const code = Number.parseInt(hex, 16);
      return Number.isFinite(code) && code >= 0 && code <= 0x10ffff
        ? String.fromCodePoint(code)
        : ' ';
    });

  return normalizeWhitespace(text);
}

export function normalizeWhitespace(input: string): string {
  return input
    .replace(/\r\n?/g, '\n')
    .replace(/[ \t\f\v]+/g, ' ')
    .replace(/ *\n */g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function getElementCleanText(el: Element | null | undefined): string {
  if (!el) return '';
  const clone = el.cloneNode(true) as Element;
  const removable = clone.querySelectorAll('script, style, noscript, svg');
  for (const node of removable) {
    node.remove();
  }
  return htmlToCleanText(clone.innerHTML || clone.textContent || '');
}

export function queryFirstText(root: ParentNode, selectors: string[]): string {
  for (const selector of selectors) {
    const el = root.querySelector(selector);
    if (!el) continue;
    const text = getElementCleanText(el);
    if (text.length > 0) return text;
  }
  return '';
}

export function parseRelativeDaysOpen(
  rawText: string | null | undefined,
  nowMs: number = Date.now(),
): number | undefined {
  if (!rawText) return undefined;
  const text = rawText.trim();
  if (!text) return undefined;

  const lower = text.toLowerCase();

  // Direct relative indicators first
  if (
    /^today$/.test(lower) ||
    /\b(?:just now|posted today|reposted today|listed today|updated today|few seconds ago|minutes? ago|an hour ago|hours? ago)\b/.test(
      lower,
    )
  ) {
    const hrMatch = lower.match(/\b(\d+)\s*hours?\s*ago\b/);
    if (hrMatch?.[1]) {
      return Math.max(0, Number.parseInt(hrMatch[1], 10) / 24);
    }
    return 0;
  }
  if (/^yesterday$/.test(lower) || /\b(?:posted|reposted|active|listed|updated)\s+yesterday\b/.test(lower)) {
    return 1;
  }

  const relMatch =
    lower.match(
      /\b(?:posted|reposted|active|listed|updated)\b[^0-9]{0,20}(?:over\s+)?(\d+)\s*\+?\s*(days?|weeks?|months?|years?)\b/,
    ) ??
    lower.match(
      /(?:over\s+)?(\d+)\s*\+?\s*(days?|weeks?|months?|years?)\s+ago\b/,
    );
  if (relMatch?.[1] && relMatch[2]) {
    const count = Number.parseInt(relMatch[1], 10);
    if (!Number.isFinite(count) || count < 0) return undefined;
    const unit = relMatch[2];
    if (unit.startsWith('day')) return count;
    if (unit.startsWith('week')) return count * 7;
    if (unit.startsWith('month')) return count * 30;
    if (unit.startsWith('year')) return count * 365;
  }

  // ISO / absolute date parsing (guard against arbitrary numbers matching Date.parse)
  if (/\d{4}-\d{2}-\d{2}/.test(text) || /\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b/i.test(text)) {
    const parsed = Date.parse(text);
    if (Number.isFinite(parsed)) {
      const diffDays = (nowMs - parsed) / 86_400_000;
      if (diffDays >= -1 && diffDays < 3650) {
        return Math.max(0, Math.round(diffDays * 10) / 10);
      }
    }
  }

  return undefined;
}

const NOT_FUNDING_LOOKAHEAD =
  '(?!\\s*(?:[mb]\\b|(?:million|billion|series|funding|raised|valuation|arr|revenue)\\b))';

const MONEY_NUM = '(?:\\d{1,3}(?:,\\d{3})+|\\d{2,3})(?:\\.\\d{2})?(?!\\d)';

const COMPENSATION_REGEX = new RegExp(
  `(\\$\\s?${MONEY_NUM}${NOT_FUNDING_LOOKAHEAD}(?:\\s*(?:[-–—]|\\bto\\b)\\s*\\$?\\s?${MONEY_NUM}${NOT_FUNDING_LOOKAHEAD})?\\s*(?:\\/?\\s*(?:yr|year|annually|annual|hr|hour|hourly|mo|month|wk|week|weekly|k)\\b)?|\\b\\d{2,3}\\s?k\\s*(?:[-–—]|\\bto\\b)\\s*\\$?\\d{2,3}\\s?k\\b|(?:€|£)\\s?${MONEY_NUM}${NOT_FUNDING_LOOKAHEAD}(?:\\s*(?:[-–—]|\\bto\\b)\\s*(?:€|£)?\\s?${MONEY_NUM}${NOT_FUNDING_LOOKAHEAD})?)`,
  'i',
);

const SALARY_KEYWORDS_REGEX =
  /\b(?:base salary|compensation range|pay range|salary range|hourly rate|annual salary)\s*[:\-]?\s*([^\n]{3,80})/i;

export function detectCompensation(text: string): {
  hasCompensation: boolean;
  compensationText?: string;
} {
  if (!text) return { hasCompensation: false };

  const kwMatch = text.match(SALARY_KEYWORDS_REGEX);
  if (kwMatch?.[1]) {
    const rangeMatch = kwMatch[1].match(COMPENSATION_REGEX);
    if (rangeMatch?.[0]) {
      return { hasCompensation: true, compensationText: rangeMatch[0].trim() };
    }
  }

  const directMatch = text.match(COMPENSATION_REGEX);
  if (directMatch?.[0]) {
    // Filter out tiny meaningless numbers unless tied to hourly/weekly/monthly/annual cue
    const matched = directMatch[0].trim();
    if (
      /\d{3}/.test(matched) ||
      /\b(?:k|hr|hour|hourly|yr|year|annual|annually|mo|month|wk|week|weekly)\b/i.test(matched)
    ) {
      return { hasCompensation: true, compensationText: matched };
    }
  }

  return { hasCompensation: false };
}

export function detectRemote(text: string): boolean {
  if (!text) return false;
  return /\b(?:remote|work from home|wfh|fully distributed|anywhere in the (?:us|world)|telecommute)\b/i.test(
    text,
  );
}

export function detectRepostSignal(text: string): boolean {
  if (!text) return false;
  return /\b(?:reposted|re-posted|relisted|re-listed)\b/i.test(text);
}

export interface JsonLdJobPosting {
  title?: string;
  company?: string;
  location?: string;
  description?: string;
  postedAt?: string;
  hasCompensation?: boolean;
  compensationText?: string;
  remoteFlag?: boolean;
}

function asRecord(val: unknown): Record<string, unknown> | null {
  return val !== null && typeof val === 'object' && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function extractJobPostingNode(node: unknown): Record<string, unknown> | null {
  if (Array.isArray(node)) {
    for (const item of node) {
      const found = extractJobPostingNode(item);
      if (found) return found;
    }
    return null;
  }
  const rec = asRecord(node);
  if (!rec) return null;
  const typeVal = rec['@type'];
  if (typeVal === 'JobPosting' || (Array.isArray(typeVal) && typeVal.includes('JobPosting'))) {
    return rec;
  }
  if (rec['@graph']) {
    return extractJobPostingNode(rec['@graph']);
  }
  return null;
}

export function parseJsonLdJobPosting(doc: Document): JsonLdJobPosting | null {
  const scripts = doc.querySelectorAll('script[type="application/ld+json"]');
  for (const script of scripts) {
    const raw = script.textContent?.trim();
    if (!raw) continue;
    try {
      const parsed: unknown = JSON.parse(raw);
      const job = extractJobPostingNode(parsed);
      if (!job) continue;

      const org = asRecord(job.hiringOrganization);
      const company = typeof org?.name === 'string' ? org.name.trim() : undefined;

      let location: string | undefined;
      const jobLoc = Array.isArray(job.jobLocation) ? job.jobLocation[0] : job.jobLocation;
      const jobLocRec = asRecord(jobLoc);
      const address = asRecord(jobLocRec?.address);
      if (address) {
        const parts = [address.addressLocality, address.addressRegion, address.addressCountry]
          .filter((p): p is string => typeof p === 'string' && p.trim().length > 0)
          .map((p) => p.trim());
        if (parts.length > 0) location = parts.join(', ');
      }

      const baseSalary = asRecord(job.baseSalary);
      const hasCompensation = Boolean(baseSalary);
      let compensationText: string | undefined;
      if (baseSalary) {
        const val = asRecord(baseSalary.value);
        const currency = typeof baseSalary.currency === 'string' ? baseSalary.currency : '';
        if (val?.minValue !== undefined && val?.maxValue !== undefined) {
          compensationText = `${currency} ${String(val.minValue)} - ${String(val.maxValue)}`.trim();
        } else if (val?.value !== undefined) {
          compensationText = `${currency} ${String(val.value)}`.trim();
        }
      }

      const remoteFlag =
        job.jobLocationType === 'TELECOMMUTE' ||
        (typeof location === 'string' && detectRemote(location));

      return {
        title: typeof job.title === 'string' ? job.title.trim() : undefined,
        company,
        location,
        description:
          typeof job.description === 'string' ? htmlToCleanText(job.description) : undefined,
        postedAt: typeof job.datePosted === 'string' ? job.datePosted.trim() : undefined,
        hasCompensation,
        compensationText,
        remoteFlag,
      };
    } catch {
      // Ignore malformed JSON-LD script blocks
    }
  }
  return null;
}
