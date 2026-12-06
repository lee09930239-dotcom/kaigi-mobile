// 程式檢查（不需要 AI）：語法、重複 key 等明顯錯誤。用法：node .github/code-check/check.mjs
// 會擋下「AI 輸出被截斷」造成的半截檔案。
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const files = execSync('git ls-files', { encoding: 'utf8' }).split('\n').filter(Boolean)
  .filter(f => !f.startsWith('.github/code-check/') && !/(^|\/)node_modules\//.test(f));
const errs = [];
const isModule = s => /^\s*(import\s[^(]|export\s)/m.test(s);
function syntax(code, label) {
  if (isModule(code)) return; // ES module：不檢查
  try { new Function(code); } catch (e) { errs.push(`${label}：${e.message}`); }
}
const lintTargets = [];
for (const f of files) {
  const ext = path.extname(f).toLowerCase();
  let src;
  try { src = fs.readFileSync(f, 'utf8'); } catch { continue; }
  if (ext === '.js' || ext === '.gs') { syntax(src, f); if (!isModule(src)) lintTargets.push(f); }
  else if (ext === '.html' && !src.includes('<?')) {
    const re = /<script(\s[^>]*)?>([\s\S]*?)<\/script>/gi; let m, n = 0;
    while ((m = re.exec(src))) {
      n++; const attrs = m[1] || '';
      if (/\ssrc=/i.test(attrs) || (/type=/i.test(attrs) && !/type=["']?(text|application)\/javascript/i.test(attrs))) continue;
      syntax(m[2], `${f}（第 ${n} 段 script）`);
    }
  } else if (ext === '.json' || ext === '.webmanifest') {
    try { JSON.parse(src); } catch (e) { errs.push(`${f}：JSON 格式錯誤 ${e.message}`); }
  } else if (ext === '.py') {
    try { execSync(`python3 -c "import sys; compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')" "${f}"`, { stdio: 'pipe' }); }
    catch (e) { errs.push(`${f}：${String(e.stderr).trim().split('\n').slice(-2).join(' ')}`); }
  } else if (ext === '.ps1') {
    if (/[^\x00-\x7f]/.test(src)) errs.push(`${f}：有非 ASCII 字元（Windows PowerShell 5.1 會亂碼）`);
  }
}
// eslint：只抓重複 key、重複宣告等明顯錯誤（GAS 多檔共用全域，所以不抓未定義變數）
if (lintTargets.length && process.env.SKIP_LINT !== '1') {
  fs.copyFileSync('.github/code-check/eslint.config.mjs', 'eslint.config.mjs');
  try {
    execSync(`npx --yes eslint@9 --no-warn-ignored ${lintTargets.map(f => JSON.stringify(f)).join(' ')}`, { stdio: 'pipe', encoding: 'utf8' });
  } catch (e) {
    const out = (e.stdout || '') + (e.stderr || '');
    if (/error/i.test(out)) errs.push('eslint：\n' + out.trim().split('\n').filter(l => l.trim()).slice(0, 30).join('\n'));
  } finally { fs.rmSync('eslint.config.mjs', { force: true }); }
}
const report = errs.length ? `## ❌ 程式檢查：${errs.length} 個問題\n\n` + errs.map(e => '- ' + e).join('\n') : '## ✅ 程式檢查：全部通過';
console.log(report);
if (process.env.GITHUB_STEP_SUMMARY) fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, report + '\n');
fs.writeFileSync('code-check-report.md', report + '\n');
process.exit(errs.length ? 1 : 0);
