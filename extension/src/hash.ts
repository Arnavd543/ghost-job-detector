function toHex(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += (bytes[i] ?? 0).toString(16).padStart(2, '0');
  }
  return out;
}

/**
 * Deterministic pure-JS fallback hash (two independent 64-bit-ish FNV-1a passes
 * formatted as 64 hex chars) used only when crypto.subtle is unavailable.
 */
function fallbackHashHex(input: string): string {
  const seeds = [
    0x811c9dc5, 0x01000193, 0xdeadbeef, 0x9e3779b9,
    0x85ebca6b, 0xc2b2ae35, 0x27d4eb2f, 0x165667b1,
  ];
  const state = seeds.map((s) => s >>> 0);
  for (let i = 0; i < input.length; i++) {
    const code = input.charCodeAt(i);
    for (let j = 0; j < state.length; j++) {
      const h = (state[j] ?? 0) ^ (code + j * 31);
      state[j] = Math.imul(h, 0x01000193) >>> 0;
    }
  }
  return state.map((v) => v.toString(16).padStart(8, '0')).join('');
}

export async function sha256Hex(input: string): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (subtle && typeof subtle.digest === 'function') {
    const encoded = new TextEncoder().encode(input);
    const digest = await subtle.digest('SHA-256', encoded);
    return toHex(new Uint8Array(digest));
  }
  return fallbackHashHex(input);
}
