import { describe, expect, it, vi } from 'vitest';
import { parseAtsTarget, verifyAtsLiveness } from '../src/ats_verify';

const LEVER_UUID_1 = '11111111-2222-4333-8444-555555555555';
const ASHBY_UUID_A = 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee';
const ASHBY_UUID_Z = 'ffffffff-bbbb-4ccc-8ddd-eeeeeeeeeeee';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('parseAtsTarget', () => {
  it('parses Greenhouse, Lever, and Ashby targets with validated IDs', () => {
    const ghClassic = parseAtsTarget('https://boards.greenhouse.io/acme/jobs/123456');
    expect(ghClassic).toEqual({
      platform: 'greenhouse',
      boardToken: 'acme',
      jobId: '123456',
      endpointUrl: 'https://boards-api.greenhouse.io/v1/boards/acme/jobs/123456',
    });

    const ghModern = parseAtsTarget('https://job-boards.greenhouse.io/acme/jobs/654321');
    expect(ghModern?.endpointUrl).toBe(
      'https://boards-api.greenhouse.io/v1/boards/acme/jobs/654321',
    );

    const ghQuery = parseAtsTarget('https://boards.greenhouse.io/acme?gh_jid=999');
    expect(ghQuery?.jobId).toBe('999');

    const ghEmbed = parseAtsTarget(
      'https://boards.greenhouse.io/embed/job_app?for=acme&token=424242',
    );
    expect(ghEmbed).toEqual({
      platform: 'greenhouse',
      boardToken: 'acme',
      jobId: '424242',
      endpointUrl: 'https://boards-api.greenhouse.io/v1/boards/acme/jobs/424242',
    });

    const lever = parseAtsTarget(`https://jobs.lever.co/acme/${LEVER_UUID_1}`);
    expect(lever).toEqual({
      platform: 'lever',
      boardToken: 'acme',
      jobId: LEVER_UUID_1,
      endpointUrl: `https://api.lever.co/v0/postings/acme/${LEVER_UUID_1}`,
    });

    const ashby = parseAtsTarget(`https://jobs.ashbyhq.com/acme/${ASHBY_UUID_A}`);
    expect(ashby).toEqual({
      platform: 'ashby',
      boardToken: 'acme',
      jobId: ASHBY_UUID_A,
      endpointUrl: 'https://api.ashbyhq.com/posting-api/job-board/acme?includeCompensation=true',
    });
  });

  it('returns null for LinkedIn, malformed URLs, board index pages, and invalid IDs', () => {
    expect(parseAtsTarget('https://www.linkedin.com/jobs/view/12345/')).toBeNull();
    expect(parseAtsTarget('not-a-url')).toBeNull();
    expect(parseAtsTarget('https://boards.greenhouse.io/stripe')).toBeNull();
    expect(parseAtsTarget('https://boards.greenhouse.io/stripe/jobs')).toBeNull();
    expect(parseAtsTarget('https://boards.greenhouse.io/stripe/jobs/not-a-number')).toBeNull();
    expect(parseAtsTarget('https://jobs.lever.co/acme')).toBeNull();
    expect(parseAtsTarget('https://jobs.lever.co/acme/not-a-uuid')).toBeNull();
    expect(parseAtsTarget('https://jobs.ashbyhq.com/linear')).toBeNull();
    expect(parseAtsTarget('https://jobs.ashbyhq.com/linear/jobs')).toBeNull();
    expect(parseAtsTarget('https://jobs.ashbyhq.com/linear/not-a-uuid')).toBeNull();
  });
});

describe('verifyAtsLiveness', () => {
  it('handles Greenhouse 200 active, 404 missing, 429 and 500 errors without throwing', async () => {
    const target = parseAtsTarget('https://boards.greenhouse.io/acme/jobs/101')!;

    const okFetch = vi.fn().mockResolvedValue(
      jsonResponse({
        first_published: '2026-05-01T00:00:00Z',
        pay_input_ranges: [{ min_cents: 10000000 }],
      }),
    );
    const active = await verifyAtsLiveness(target, { fetchFn: okFetch });
    expect(active.status).toBe('active');
    expect(active.postedAt).toBe('2026-05-01T00:00:00Z');
    expect(active.hasCompensation).toBe(true);

    const missingFetch = vi.fn().mockResolvedValue(new Response('', { status: 404 }));
    const missing = await verifyAtsLiveness(target, { fetchFn: missingFetch });
    expect(missing.status).toBe('missing');

    const rateFetch = vi.fn().mockResolvedValue(new Response('', { status: 429 }));
    const rateErr = await verifyAtsLiveness(target, { fetchFn: rateFetch });
    expect(rateErr.status).toBe('error');

    const serverFetch = vi.fn().mockResolvedValue(new Response('', { status: 500 }));
    const serverErr = await verifyAtsLiveness(target, { fetchFn: serverFetch });
    expect(serverErr.status).toBe('error');
  });

  it('handles Lever 200 active and 404 missing', async () => {
    const target = parseAtsTarget(`https://jobs.lever.co/acme/${LEVER_UUID_1}`)!;
    const createdAt = Date.parse('2026-04-10T10:00:00Z');

    const okFetch = vi.fn().mockResolvedValue(
      jsonResponse({ createdAt, salaryRange: { min: 120000, max: 160000 } }),
    );
    const active = await verifyAtsLiveness(target, { fetchFn: okFetch });
    expect(active.status).toBe('active');
    expect(active.postedAt).toBe('2026-04-10T10:00:00.000Z');
    expect(active.hasCompensation).toBe(true);

    const missingFetch = vi.fn().mockResolvedValue(new Response('', { status: 404 }));
    const missing = await verifyAtsLiveness(target, { fetchFn: missingFetch });
    expect(missing.status).toBe('missing');
  });

  it('handles Ashby board lookup (found -> active, absent -> missing)', async () => {
    const targetFound = parseAtsTarget(`https://jobs.ashbyhq.com/acme/${ASHBY_UUID_A}`)!;
    const targetMissing = parseAtsTarget(`https://jobs.ashbyhq.com/acme/${ASHBY_UUID_Z}`)!;

    const boardPayload = {
      jobs: [
        {
          id: ASHBY_UUID_A,
          publishedAt: '2026-05-15T12:00:00Z',
          compensation: { compensationTierSummary: '$150K - $190K' },
        },
      ],
    };
    const fetchFn = vi.fn().mockImplementation(() => Promise.resolve(jsonResponse(boardPayload)));

    const found = await verifyAtsLiveness(targetFound, { fetchFn });
    expect(found.status).toBe('active');
    expect(found.postedAt).toBe('2026-05-15T12:00:00Z');
    expect(found.hasCompensation).toBe(true);

    const missing = await verifyAtsLiveness(targetMissing, { fetchFn });
    expect(missing.status).toBe('missing');
  });

  it('aborts cleanly on timeout without hanging', async () => {
    const target = parseAtsTarget('https://boards.greenhouse.io/acme/jobs/999999')!;
    const hangingFetch = vi.fn().mockImplementation((_url: string, init?: RequestInit) => {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          const err = new Error('The operation was aborted.');
          err.name = 'AbortError';
          reject(err);
        });
      });
    });

    const res = await verifyAtsLiveness(target, {
      fetchFn: hangingFetch,
      timeoutMs: 30,
    });
    expect(res.status).toBe('error');
    expect(res.message).toMatch(/timed out/i);
  });
});
