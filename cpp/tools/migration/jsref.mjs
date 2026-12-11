// The retired JavaScript 3D implementation, for the comparison scripts in this directory: the last commit that had
// it (JS_COMMIT), extracted from the git history into cpp/build/js_<commit>/ on first use.
// TOPOPT_JS=<dir> uses another tree (one with src/, demo/ and 3d.html of some commit).
import fs from 'fs';
import path from 'path';
import { execSync } from 'child_process';

export const ROOT = new URL('../../../', import.meta.url).pathname;
export const JS_COMMIT = '7a7f529';
export const OUT = ROOT + 'cpp/build/migration/';
fs.mkdirSync(OUT, { recursive: true });

function snapshot() {
  const dir = `${ROOT}cpp/build/js_${JS_COMMIT}/`;
  if (!fs.existsSync(dir + 'src/topopt3d_fast.js')) {
    fs.mkdirSync(dir, { recursive: true });
    execSync(`git -C "${ROOT}" archive ${JS_COMMIT} 3d.html src demo | tar -x -C "${dir}"`, { stdio: ['ignore', 'ignore', 'inherit'] });
  }
  return dir;
}
export const JS_ROOT = process.env.TOPOPT_JS ? path.resolve(process.env.TOPOPT_JS) + '/' : snapshot();
