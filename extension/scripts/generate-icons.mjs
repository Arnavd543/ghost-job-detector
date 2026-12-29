import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateSync } from 'node:zlib';

const __dirname = dirname(fileURLToPath(import.meta.url));
const outDir = resolve(__dirname, '../public/icons');

const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  }
  CRC_TABLE[i] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const typeBuf = Buffer.from(type, 'ascii');
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function insideRoundedRect(x, y, size, radius) {
  const cx = Math.max(radius, Math.min(size - 1 - radius, x));
  const cy = Math.max(radius, Math.min(size - 1 - radius, y));
  const dx = x - cx;
  const dy = y - cy;
  return dx * dx + dy * dy <= radius * radius;
}

function renderIconPng(size) {
  const raw = Buffer.alloc(size * (1 + size * 4));
  const radius = size * 0.22;

  for (let y = 0; y < size; y++) {
    const rowStart = y * (1 + size * 4);
    raw[rowStart] = 0; // filter byte: None
    const ny = (y + 0.5) / size;

    for (let x = 0; x < size; x++) {
      const nx = (x + 0.5) / size;
      const idx = rowStart + 1 + x * 4;

      if (!insideRoundedRect(x + 0.5, y + 0.5, size, radius)) {
        raw[idx] = 0;
        raw[idx + 1] = 0;
        raw[idx + 2] = 0;
        raw[idx + 3] = 0;
        continue;
      }

      // Dark slate gradient background (#0f172a -> #1e293b)
      let r = Math.round(15 + ny * 18);
      let g = Math.round(23 + ny * 22);
      let b = Math.round(42 + ny * 28);
      let a = 255;

      // Subtle emerald border glow near edge
      const distEdge = Math.min(nx, 1 - nx, ny, 1 - ny);
      if (distEdge < 0.06) {
        r = Math.round(r * 0.5 + 16 * 0.5);
        g = Math.round(g * 0.5 + 185 * 0.5);
        b = Math.round(b * 0.5 + 129 * 0.5);
      }

      // Minimal stylized ghost silhouette in center (light crisp slate-white)
      const gx = (nx - 0.5) / 0.27;
      const gy = (ny - 0.44) / 0.28;
      const inHead = gy <= 0.15 && gx * gx + gy * gy <= 1.0;
      const inBody = Math.abs(gx) <= 1.0 && gy >= 0.0 && gy <= 0.95;
      let inWaveCutout = false;
      if (inBody && gy > 0.72) {
        const wave = Math.sin((gx + 1.0) * Math.PI * 1.5);
        inWaveCutout = gy > 0.84 + wave * 0.11;
      }

      if ((inHead || inBody) && !inWaveCutout) {
        r = 241;
        g = 245;
        b = 249;

        // Ghost eyes (dark slate)
        const eyeDistL = Math.hypot((gx + 0.36) / 0.16, (gy + 0.06) / 0.22);
        const eyeDistR = Math.hypot((gx - 0.36) / 0.16, (gy + 0.06) / 0.22);
        if (eyeDistL <= 1.0 || eyeDistR <= 1.0) {
          r = 15;
          g = 23;
          b = 42;
        }
      }

      // Small radar/shield dot (emerald #10b981) bottom-right
      const dotDist = Math.hypot(nx - 0.76, ny - 0.76);
      if (dotDist < 0.11) {
        r = 16;
        g = 185;
        b = 129;
      } else if (dotDist < 0.14) {
        r = 15;
        g = 23;
        b = 42;
      }

      raw[idx] = r;
      raw[idx + 1] = g;
      raw[idx + 2] = b;
      raw[idx + 3] = a;
    }
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const idat = deflateSync(raw, { level: 9 });
  return Buffer.concat([
    signature,
    chunk('IHDR', ihdr),
    chunk('IDAT', idat),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

mkdirSync(outDir, { recursive: true });
for (const size of [16, 48, 128]) {
  const filePath = resolve(outDir, `icon-${size}.png`);
  writeFileSync(filePath, renderIconPng(size));
  console.log(`Generated ${filePath}`);
}
