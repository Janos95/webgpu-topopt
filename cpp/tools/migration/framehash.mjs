#!/usr/bin/env node
// stands in for ffmpeg: reads raw RGBA frames (-s WxH) from stdin and writes one SHA-256 per frame to $FRAME_HASH_OUT
import crypto from 'crypto'; import fs from 'fs';
const a = process.argv.slice(2), s = a[a.indexOf('-s') + 1].split('x').map(Number), FS = s[0] * s[1] * 4;
const out = fs.createWriteStream(process.env.FRAME_HASH_OUT);
let pend = [], have = 0, n = 0;
process.stdin.on('data', c => { pend.push(c); have += c.length;
  while (have >= FS) { const all = Buffer.concat(pend); const h = crypto.createHash('sha256').update(all.subarray(0, FS)).digest('hex'); out.write(`${n++} ${h}\n`); const rest = all.subarray(FS); pend = rest.length ? [rest] : []; have = rest.length; } });
process.stdin.on('end', () => out.end());
