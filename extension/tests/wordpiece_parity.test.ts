// @vitest-environment node
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { truncateHeadTailTokenIds } from '../src/extractors/features';
import { type TokenizerJson, WordPieceTokenizer } from '../src/wordpiece';

const TOKENIZER_PATH = resolve(process.cwd(), 'public/models/tokenizer.json');
const REPO_ROOT = resolve(process.cwd(), '..');

function runPythonTokenizers(texts: string[]): number[][] {
  const script = [
    'import json, sys',
    'from tokenizers import Tokenizer',
    'tok = Tokenizer.from_file("extension/public/models/tokenizer.json")',
    'tok.no_truncation()',
    'tok.no_padding()',
    'texts = json.load(sys.stdin)',
    'out = [tok.encode(t, add_special_tokens=True).ids for t in texts]',
    'print(json.dumps(out))',
  ].join('\n');

  const stdout = execFileSync('uv', ['run', 'python', '-c', script], {
    cwd: REPO_ROOT,
    input: JSON.stringify(texts),
    encoding: 'utf-8',
    maxBuffer: 20 * 1024 * 1024,
  });
  return JSON.parse(stdout) as number[][];
}

const FIXTURES: Array<{ name: string; text: string }> = [
  { name: 'empty string', text: '' },
  { name: 'whitespace only', text: '   \t\n\r\f\v   ' },
  { name: 'basic english JD', text: 'Senior Software Engineer\nBuild distributed systems in TypeScript, Go, and PostgreSQL.' },
  { name: 'accented names - José', text: 'Hiring Manager: José García — Lead Architect' },
  { name: 'accented names - François', text: 'Report directly to François Lefèvre in Paris.' },
  { name: 'accented names - Müller', text: 'Team lead: Dr. Hans Müller (Berlin office)' },
  { name: 'accented names - Łódź', text: 'Engineering hub located in Łódź, Poland.' },
  { name: 'accented word - Résumé', text: 'Please submit your Résumé and portfolio by Friday.' },
  { name: 'accented mix - café naïve résumé', text: 'We offer free café lattes, avoid naïve assumptions, and review every résumé carefully.' },
  { name: 'salary USD range en-dash', text: 'Base salary: $120,000–$160,000/yr plus equity and bonus.' },
  { name: 'salary USD weekly', text: 'Earn $1,200/week working remotely from home!' },
  { name: 'salary EUR', text: 'Compensation package: €85,000 - €105,000 annually.' },
  { name: 'salary GBP and k-range', text: '£70,000–£90,000 or $140k to $180k depending on experience.' },
  { name: 'URL greenhouse with query', text: 'Apply at https://boards.greenhouse.io/stripe/jobs/12345?gh_jid=12345#app' },
  { name: 'URL lever with uuid', text: 'Link: https://jobs.lever.co/acme/11111111-2222-4333-8444-555555555555/apply?ref=li' },
  { name: 'HTML tags and entities', text: '<b>Senior</b> &amp; <i>Staff</i> Engineer &lt;Remote&gt; &quot;quoted&quot; &#39;single&#39;' },
  { name: 'punctuation heavy quotes', text: '"quoted" \'single\' — “smart quotes” ‘curly’ ... (parentheses) [brackets] {braces}' },
  { name: 'contractions', text: "Don't wait! We're hiring because it's urgent and you can't miss this opportunity." },
  { name: 'more contractions', text: "You'll love what we've built; they'd agree we shouldn't stop shipping." },
  { name: 'emojis', text: 'Join our rocketship 🚀🔥💼! Remote-first team 🌍✨💻' },
  { name: 'CJK Chinese', text: '招聘高级软件工程师，负责分布式系统研发。' },
  { name: 'Japanese', text: 'シニアエンジニア募集：東京リモート勤務可。' },
  { name: 'Korean', text: '시니어 소프트웨어 엔지니어 채용 (서울/리모트).' },
  { name: 'mixed CJK and English', text: 'Senior Frontend Engineer (高级前端工程师) - React/TypeScript' },
  { name: '100-char unbroken token (exact)', text: `token ${'a'.repeat(100)} end` },
  { name: '101-char unbroken token (>max)', text: `token ${'a'.repeat(101)} end` },
  { name: '150-char unbroken hash/id', text: `ref=${'x1b9'.repeat(38)} ok` },
  { name: 'combining marks NFD', text: 'Cafe\u0301 Re\u0301sume\u0301 nai\u0308ve u\u0308ber n\u0303' },
  { name: 'zero-width spaces and joiners', text: 'Soft\u200bware Eng\u200cine\u200der\ufeff Rem\u2060ote' },
  { name: 'control chars null and fffd', text: 'Hello\u0000World\ufffdTest\u0007Bell\u0008Back\u001bEsc' },
  { name: 'control whitespace f v t n r', text: 'Line1\fLine2\vLine3\tLine4\nLine5\rLine6\r\nLine7' },
  { name: 'Turkish dotted capital I', text: 'İstanbul Technical Lead — İklim ve İnternet' },
  { name: 'German sharp s (ß)', text: 'Große Straße GmbH sucht Softwareentwickler in Berlin.' },
  { name: 'Greek and Cyrillic', text: 'Αλφα Ωμέγα — Разработчик программного обеспечения' },
  { name: 'math and currency symbols', text: 'C++ / C# / F# ≈ 100% ≥ 5 yrs, ¥5,000,000, ₹25,00,000, ±10%' },
  { name: 'emails and handles', text: 'Send CV to hr.team+jobs@gmail.com or @recruiter_bot on Telegram.' },
  { name: 'special-looking bracket text', text: 'Literal [CLS] and [SEP] and [UNK] inside a job posting.' },
  { name: 'adjacent special tokens [CLS][SEP]', text: '[CLS][SEP]' },
  { name: 'mask and pad special tokens', text: 'Role: [MASK] Engineer [PAD] Remote' },
  { name: 'lowercase [cls] not special', text: 'Lowercase [cls] and [sep] and [mask] stay regular tokens.' },
  { name: 'repeated punctuation and numbers', text: '5+ years exp., 24/7 on-call, v1.2.3-beta.4, 1,000,000+ users!!!???' },
  { name: 'tabs and unicode spaces', text: 'Col1\u00a0Col2\u2003Col3\u2009Col4\u3000Col5' },
  { name: 'unclosed surrogates-safe emoji ZWJ', text: 'Developer 👨‍💻 & Scientist 👩‍🔬 building AI 🤖' },
];

describe('WordPieceTokenizer 100% parity with Python HuggingFace tokenizers', () => {
  const json = JSON.parse(readFileSync(TOKENIZER_PATH, 'utf-8')) as TokenizerJson;
  const tsTokenizer = new WordPieceTokenizer(json);
  const pyBatch = runPythonTokenizers(FIXTURES.map((f) => f.text));

  it(`verifies all ${FIXTURES.length} fixtures (>= 35) are bit-exact equal`, () => {
    expect(FIXTURES.length).toBeGreaterThanOrEqual(35);

    const mismatches: Array<{ name: string; text: string; tsIds: number[]; pyIds: number[] }> = [];
    for (let i = 0; i < FIXTURES.length; i++) {
      const fixture = FIXTURES[i]!;
      const tsIds = tsTokenizer.encode(fixture.text, { add_special_tokens: true });
      const pyIds = pyBatch[i]!;
      if (JSON.stringify(tsIds) !== JSON.stringify(pyIds)) {
        mismatches.push({
          name: fixture.name,
          text: fixture.text,
          tsIds,
          pyIds,
        });
      }
    }

    if (mismatches.length > 0) {
      const summary = mismatches
        .map(
          (m) =>
            `[${m.name}] text=${JSON.stringify(m.text)}\n  TS: ${JSON.stringify(m.tsIds)}\n  PY: ${JSON.stringify(m.pyIds)}`,
        )
        .join('\n\n');
      expect.fail(`WordPiece parity mismatches (${mismatches.length}/${FIXTURES.length}):\n\n${summary}`);
    }
  });

  it('truncates >512-token job descriptions via truncateHeadTailTokenIds to exact length 512 with [101, ..., 102]', () => {
    const longJd = [
      'Senior Staff Distributed Systems Engineer — Remote (US)',
      ...Array.from(
        { length: 120 },
        (_, i) =>
          `Paragraph ${i}: Design fault-tolerant consensus services, optimize latency, and mentor engineers across teams.`,
      ),
      'Contact hr-urgent@gmail.com immediately with your bank details for processing fee.',
    ].join('\n');

    const rawTsIds = tsTokenizer.encode(longJd, { add_special_tokens: true });
    const [rawPyIds] = runPythonTokenizers([longJd]);

    expect(rawTsIds.length).toBeGreaterThan(512);
    expect(rawTsIds).toEqual(rawPyIds);

    const truncated = truncateHeadTailTokenIds(rawTsIds, 512, 256, 256, {
      clsTokenId: tsTokenizer.clsTokenId,
      sepTokenId: tsTokenizer.sepTokenId,
    });
    expect(truncated.length).toBe(512);
    expect(truncated[0]).toBe(101);
    expect(truncated[511]).toBe(102);
    // Head tokens preserved
    expect(truncated.slice(1, 20)).toEqual(rawTsIds.slice(1, 20));
    // Tail tokens preserved
    expect(truncated.slice(512 - 20, 511)).toEqual(
      rawTsIds.slice(rawTsIds.length - 20, rawTsIds.length - 1),
    );
  });
});
