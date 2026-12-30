import { parseAshbyIds } from './extractors/ashby';
import { parseGreenhouseIds } from './extractors/greenhouse';
import { parseLeverIds } from './extractors/lever';
import type { AtsVerification, ExtractedJob } from './types';

export interface AtsTarget {
  platform: 'greenhouse' | 'lever' | 'ashby';
  boardToken: string;
  jobId: string;
  endpointUrl: string;
}

export interface AshbyBoardJobMeta {
  postedAt?: string;
  hasCompensation?: boolean;
}

export type AshbyBoardIndex = Record<string, AshbyBoardJobMeta>;

export interface VerifyAtsOptions {
  fetchFn?: typeof fetch;
  timeoutMs?: number;
  nowMs?: number;
}

const DEFAULT_TIMEOUT_MS = 4000;
const GREENHOUSE_JOB_ID_RE = /^\d+$/;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function isValidJobId(platform: AtsTarget['platform'], jobId: string): boolean {
  return platform === 'greenhouse' ? GREENHOUSE_JOB_ID_RE.test(jobId) : UUID_RE.test(jobId);
}

export function parseAtsTarget(url: string, job?: Partial<ExtractedJob>): AtsTarget | null {
  try {
    const parsed = new URL(url);
    const host = parsed.hostname.toLowerCase();

    if (host === 'boards.greenhouse.io' || host === 'job-boards.greenhouse.io') {
      const ids = parseGreenhouseIds(url);
      const boardToken = job?.atsBoardToken ?? ids.atsBoardToken;
      const jobId = job?.atsJobId ?? ids.atsJobId;
      if (!boardToken || !jobId || !isValidJobId('greenhouse', jobId)) return null;
      return {
        platform: 'greenhouse',
        boardToken,
        jobId,
        endpointUrl: `https://boards-api.greenhouse.io/v1/boards/${encodeURIComponent(boardToken)}/jobs/${encodeURIComponent(jobId)}`,
      };
    }

    if (host === 'jobs.lever.co') {
      const ids = parseLeverIds(url);
      const boardToken = job?.atsBoardToken ?? ids.atsBoardToken;
      const jobId = job?.atsJobId ?? ids.atsJobId;
      if (!boardToken || !jobId || !isValidJobId('lever', jobId)) return null;
      return {
        platform: 'lever',
        boardToken,
        jobId,
        endpointUrl: `https://api.lever.co/v0/postings/${encodeURIComponent(boardToken)}/${encodeURIComponent(jobId)}`,
      };
    }

    if (host === 'jobs.ashbyhq.com') {
      const ids = parseAshbyIds(url);
      const boardToken = job?.atsBoardToken ?? ids.atsBoardToken;
      const jobId = job?.atsJobId ?? ids.atsJobId;
      if (!boardToken || !jobId || !isValidJobId('ashby', jobId)) return null;
      return {
        platform: 'ashby',
        boardToken,
        jobId,
        endpointUrl: `https://api.ashbyhq.com/posting-api/job-board/${encodeURIComponent(boardToken)}?includeCompensation=true`,
      };
    }

    return null;
  } catch {
    return null;
  }
}

function asRecord(val: unknown): Record<string, unknown> | null {
  return val !== null && typeof val === 'object' && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function parseGreenhousePayload(payload: unknown): {
  postedAt?: string;
  hasCompensation?: boolean;
} {
  const rec = asRecord(payload);
  if (!rec) return {};
  const postedAt =
    typeof rec.first_published === 'string'
      ? rec.first_published
      : typeof rec.updated_at === 'string'
        ? rec.updated_at
        : undefined;
  const hasCompensation = Boolean(rec.pay_input_ranges || rec.salary_range);
  return { postedAt, hasCompensation };
}

function parseLeverPayload(payload: unknown): {
  postedAt?: string;
  hasCompensation?: boolean;
} {
  const rec = asRecord(payload);
  if (!rec) return {};
  const postedAt =
    typeof rec.createdAt === 'number' && Number.isFinite(rec.createdAt)
      ? new Date(rec.createdAt).toISOString()
      : undefined;
  const hasCompensation = Boolean(rec.salaryRange);
  return { postedAt, hasCompensation };
}

function indexAshbyBoardPayload(payload: unknown): AshbyBoardIndex {
  const index: AshbyBoardIndex = {};
  const rec = asRecord(payload);
  const jobs = Array.isArray(rec?.jobs) ? rec.jobs : null;
  if (!jobs) return index;

  for (const item of jobs) {
    const j = asRecord(item);
    if (!j) continue;
    const id = typeof j.id === 'string' ? j.id : '';
    const postedAt = typeof j.publishedAt === 'string' ? j.publishedAt : undefined;
    const comp = asRecord(j.compensation);
    const hasCompensation = Boolean(
      comp?.compensationTierSummary ||
        (Array.isArray(comp?.summaryComponents) && comp.summaryComponents.length > 0),
    );
    const meta: AshbyBoardJobMeta = { postedAt, hasCompensation };

    if (id) {
      index[id] = meta;
    }
    const jobUrl = typeof j.jobUrl === 'string' ? j.jobUrl : '';
    if (jobUrl) {
      const lastSeg = jobUrl.split('/').filter(Boolean).pop();
      if (lastSeg && lastSeg !== id && UUID_RE.test(lastSeg)) {
        index[lastSeg] = meta;
      }
    }
  }
  return index;
}

export function buildAshbyVerification(
  target: AtsTarget,
  boardJobs: AshbyBoardIndex,
  checkedAt: number,
): AtsVerification {
  const meta = boardJobs[target.jobId];
  if (meta) {
    return {
      status: 'active',
      platform: 'ashby',
      url: target.endpointUrl,
      postedAt: meta.postedAt,
      hasCompensation: meta.hasCompensation,
      checkedAt,
      message: 'Verified active on Ashby public job board API.',
    };
  }
  return {
    status: 'missing',
    platform: 'ashby',
    url: target.endpointUrl,
    checkedAt,
    message: 'Posting ID not found on Ashby public job board API.',
  };
}

export type AshbyBoardFetchResult =
  | { ok: true; jobs: AshbyBoardIndex; checkedAt: number }
  | { ok: false; verification: AtsVerification };

async function fetchAtsJson(
  target: AtsTarget,
  options: VerifyAtsOptions,
): Promise<{ ok: true; payload: unknown; checkedAt: number } | { ok: false; verification: AtsVerification }> {
  const nowMs = options.nowMs ?? Date.now();
  const fetchFn = options.fetchFn ?? globalThis.fetch;
  if (typeof fetchFn !== 'function') {
    return {
      ok: false,
      verification: {
        status: 'error',
        platform: target.platform,
        url: target.endpointUrl,
        checkedAt: nowMs,
        message: 'fetch API unavailable in this environment.',
      },
    };
  }

  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetchFn(target.endpointUrl, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    });

    if (response.status === 404 || response.status === 410) {
      return {
        ok: false,
        verification: {
          status: 'missing',
          platform: target.platform,
          url: target.endpointUrl,
          checkedAt: nowMs,
          message: `ATS returned HTTP ${response.status} (posting no longer listed).`,
        },
      };
    }
    if (response.status === 429) {
      return {
        ok: false,
        verification: {
          status: 'error',
          platform: target.platform,
          url: target.endpointUrl,
          checkedAt: nowMs,
          message: 'ATS rate limit reached (HTTP 429).',
        },
      };
    }
    if (!response.ok) {
      return {
        ok: false,
        verification: {
          status: response.status >= 500 ? 'error' : 'unknown',
          platform: target.platform,
          url: target.endpointUrl,
          checkedAt: nowMs,
          message: `ATS returned HTTP ${response.status}.`,
        },
      };
    }

    const payload: unknown = await response.json();
    return { ok: true, payload, checkedAt: nowMs };
  } catch (err) {
    const isAbort = err instanceof Error && err.name === 'AbortError';
    return {
      ok: false,
      verification: {
        status: 'error',
        platform: target.platform,
        url: target.endpointUrl,
        checkedAt: nowMs,
        message: isAbort
          ? `ATS check timed out after ${timeoutMs} ms.`
          : 'ATS network check failed.',
      },
    };
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchAshbyBoardIndex(
  target: AtsTarget,
  options: VerifyAtsOptions = {},
): Promise<AshbyBoardFetchResult> {
  const res = await fetchAtsJson(target, options);
  if (!res.ok) return res;
  return { ok: true, jobs: indexAshbyBoardPayload(res.payload), checkedAt: res.checkedAt };
}

export async function verifyAtsLiveness(
  targetOrJob: AtsTarget | ExtractedJob,
  options: VerifyAtsOptions = {},
): Promise<AtsVerification> {
  const nowMs = options.nowMs ?? Date.now();
  const target =
    'endpointUrl' in targetOrJob
      ? targetOrJob
      : parseAtsTarget(targetOrJob.url, targetOrJob);

  if (!target) {
    return {
      status: 'skipped',
      checkedAt: nowMs,
      message: 'No public ATS verification endpoint for this host.',
    };
  }

  if (target.platform === 'ashby') {
    const boardRes = await fetchAshbyBoardIndex(target, options);
    if (!boardRes.ok) return boardRes.verification;
    return buildAshbyVerification(target, boardRes.jobs, boardRes.checkedAt);
  }

  const res = await fetchAtsJson(target, options);
  if (!res.ok) return res.verification;

  if (target.platform === 'greenhouse') {
    const meta = parseGreenhousePayload(res.payload);
    return {
      status: 'active',
      platform: 'greenhouse',
      url: target.endpointUrl,
      postedAt: meta.postedAt,
      hasCompensation: meta.hasCompensation,
      checkedAt: res.checkedAt,
      message: 'Verified active on Greenhouse public board API.',
    };
  }

  const meta = parseLeverPayload(res.payload);
  return {
    status: 'active',
    platform: 'lever',
    url: target.endpointUrl,
    postedAt: meta.postedAt,
    hasCompensation: meta.hasCompensation,
    checkedAt: res.checkedAt,
    message: 'Verified active on Lever public postings API.',
  };
}
