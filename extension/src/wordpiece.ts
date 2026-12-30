export interface TokenizerJsonNormalizer {
  type?: string;
  clean_text?: boolean;
  handle_chinese_chars?: boolean;
  strip_accents?: boolean | null;
  lowercase?: boolean;
}

export interface TokenizerJsonModel {
  type?: string;
  unk_token?: string;
  continuing_subword_prefix?: string;
  max_input_chars_per_word?: number;
  vocab: Record<string, number>;
}

export interface TokenizerJsonAddedToken {
  id: number;
  content: string;
  special?: boolean;
}

export interface TokenizerJson {
  normalizer?: TokenizerJsonNormalizer | null;
  model: TokenizerJsonModel;
  added_tokens?: TokenizerJsonAddedToken[];
  post_processor?: {
    special_tokens?: Record<string, { ids?: number[]; tokens?: string[] }>;
  } | null;
}

const CONTROL_OR_FORMAT_RE = /[\p{Cc}\p{Cf}]/u;
const COMBINING_MARK_RE = /\p{Mn}/gu;
const WHITESPACE_RE = /[\s\p{Zs}]/u;
const UNICODE_PUNCT_RE = /\p{P}/u;
const REGEX_META_RE = /[.*+?^${}()|[\]\\]/g;

function isControl(ch: string, cp: number): boolean {
  if (cp === 0x0000 || cp === 0xfffd) return true;
  if (ch === '\t' || ch === '\n' || ch === '\r') return false;
  return CONTROL_OR_FORMAT_RE.test(ch);
}

function isWhitespace(ch: string): boolean {
  return ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r' || WHITESPACE_RE.test(ch);
}

function isChineseChar(cp: number): boolean {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f)
  );
}

function isBertPunctuation(ch: string, cp: number): boolean {
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return UNICODE_PUNCT_RE.test(ch);
}

function lookupSpecialId(
  json: TokenizerJson,
  token: string,
  fallbackId: number,
): number {
  const fromPost = json.post_processor?.special_tokens?.[token]?.ids?.[0];
  if (typeof fromPost === 'number') return fromPost;
  const fromAdded = json.added_tokens?.find((t) => t.content === token)?.id;
  if (typeof fromAdded === 'number') return fromAdded;
  const fromVocab = json.model.vocab[token];
  if (typeof fromVocab === 'number') return fromVocab;
  return fallbackId;
}

export class WordPieceTokenizer {
  public readonly clsTokenId: number;
  public readonly sepTokenId: number;
  public readonly padTokenId: number;
  public readonly unkTokenId: number;

  private readonly vocab: Map<string, number>;
  private readonly addedTokenIds: Map<string, number>;
  private readonly addedTokenRe: RegExp | null;
  private readonly continuingPrefix: string;
  private readonly maxInputCharsPerWord: number;
  private readonly cleanText: boolean;
  private readonly handleChineseChars: boolean;
  private readonly lowercase: boolean;
  private readonly stripAccents: boolean;

  constructor(json: TokenizerJson) {
    if (!json?.model?.vocab || typeof json.model.vocab !== 'object') {
      throw new Error('Invalid tokenizer.json: missing model.vocab');
    }

    this.vocab = new Map(Object.entries(json.model.vocab));
    this.addedTokenIds = new Map();
    const addedContents: string[] = [];
    for (const token of json.added_tokens ?? []) {
      if (token.content && typeof token.id === 'number' && !this.addedTokenIds.has(token.content)) {
        this.addedTokenIds.set(token.content, token.id);
        addedContents.push(token.content);
      }
    }
    if (addedContents.length > 0) {
      addedContents.sort((a, b) => b.length - a.length);
      const pattern = addedContents.map((t) => t.replace(REGEX_META_RE, '\\$&')).join('|');
      this.addedTokenRe = new RegExp(`(${pattern})`, 'g');
    } else {
      this.addedTokenRe = null;
    }

    this.continuingPrefix = json.model.continuing_subword_prefix ?? '##';
    this.maxInputCharsPerWord = json.model.max_input_chars_per_word ?? 100;

    const unkToken = json.model.unk_token ?? '[UNK]';
    this.unkTokenId = lookupSpecialId(json, unkToken, 100);
    this.padTokenId = lookupSpecialId(json, '[PAD]', 0);
    this.clsTokenId = lookupSpecialId(json, '[CLS]', 101);
    this.sepTokenId = lookupSpecialId(json, '[SEP]', 102);

    const norm = json.normalizer;
    const isBert = !norm || norm.type === 'BertNormalizer';
    this.cleanText = norm?.clean_text ?? isBert;
    this.handleChineseChars = norm?.handle_chinese_chars ?? isBert;
    this.lowercase = norm?.lowercase ?? (norm?.type === 'Lowercase' || isBert);
    this.stripAccents =
      norm?.strip_accents === null || norm?.strip_accents === undefined
        ? this.lowercase && isBert
        : Boolean(norm.strip_accents);
  }

  private normalize(text: string): string {
    let out = '';
    for (const ch of text) {
      const cp = ch.codePointAt(0)!;
      if (this.cleanText) {
        if (isControl(ch, cp)) continue;
        if (isWhitespace(ch)) {
          out += ' ';
          continue;
        }
      }
      if (this.handleChineseChars && isChineseChar(cp)) {
        out += ` ${ch} `;
      } else {
        out += ch;
      }
    }
    if (this.lowercase) {
      out = out.toLowerCase();
    }
    if (this.stripAccents) {
      out = out.normalize('NFD').replace(COMBINING_MARK_RE, '');
    }
    return out;
  }

  private preTokenize(text: string): string[] {
    const tokens: string[] = [];
    let current = '';
    const flush = () => {
      if (current.length > 0) {
        tokens.push(current);
        current = '';
      }
    };

    for (const ch of text) {
      const cp = ch.codePointAt(0)!;
      if (isWhitespace(ch)) {
        flush();
      } else if (isBertPunctuation(ch, cp)) {
        flush();
        tokens.push(ch);
      } else {
        current += ch;
      }
    }
    flush();
    return tokens;
  }

  private encodeWord(word: string): number[] {
    const chars = Array.from(word);
    if (chars.length > this.maxInputCharsPerWord) {
      return [this.unkTokenId];
    }

    const subIds: number[] = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length;
      let matchedId: number | undefined;
      while (start < end) {
        const piece = chars.slice(start, end).join('');
        const candidate = start > 0 ? this.continuingPrefix + piece : piece;
        const id = this.vocab.get(candidate);
        if (id !== undefined) {
          matchedId = id;
          break;
        }
        end -= 1;
      }
      if (matchedId === undefined) {
        return [this.unkTokenId];
      }
      subIds.push(matchedId);
      start = end;
    }
    return subIds;
  }

  public encode(
    text: string,
    options?: { add_special_tokens?: boolean },
  ): number[] {
    const addSpecial = options?.add_special_tokens ?? true;
    const ids: number[] = addSpecial ? [this.clsTokenId] : [];
    const segments = this.addedTokenRe ? text.split(this.addedTokenRe) : [text];
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      if (!seg) continue;
      if (this.addedTokenRe && i % 2 === 1) {
        const addedId = this.addedTokenIds.get(seg);
        if (addedId !== undefined) {
          ids.push(addedId);
          continue;
        }
      }
      const normalized = this.normalize(seg);
      const words = this.preTokenize(normalized);
      for (const word of words) {
        const wordIds = this.encodeWord(word);
        for (const id of wordIds) {
          ids.push(id);
        }
      }
    }
    if (addSpecial) {
      ids.push(this.sepTokenId);
    }
    return ids;
  }
}
