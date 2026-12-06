// Gemini 改程式（給 .github/workflows/gemini-task.yml 用）：直接呼叫 Gemini API，不用 Gemini CLI。
// 1) 給 Gemini 任務＋檔案清單，讓它選要改的檔（最多 3 個）
// 2) 給它那幾個檔的內容，要它回「找這段 → 換成這段」的 JSON（只改需要的地方，不會整份重寫、不會被截斷）
// 3) 套用；找不到原文就不改並回報。結果寫到 /tmp/gemini-summary.txt、錯誤寫到 /tmp/gemini-error.txt
import { execSync } from 'node:child_process';
import fs from 'node:fs';

const key = process.env.GEMINI_API_KEY;
const task = `標題：${process.env.TASK_TITLE || ''}\n內容：\n${process.env.TASK_BODY || ''}\n補充：\n${process.env.TASK_COMMENT || ''}`;
const rules = fs.existsSync('GEMINI.md') ? fs.readFileSync('GEMINI.md', 'utf8') : '';
const fail = m => { fs.writeFileSync('/tmp/gemini-error.txt', m); console.log('錯誤：' + m); process.exit(0); };
if (!key) fail('沒有設定 GEMINI_API_KEY');

const TEXT = /\.(js|gs|mjs|html|css|json|md|py|txt|yml|yaml|webmanifest)$/i;
const files = execSync('git ls-files', { encoding: 'utf8' }).split('\n')
  .filter(f => f && TEXT.test(f) && !f.startsWith('.github/') && fs.statSync(f).size < 300000);

async function ask(prompt) {
  const models = (process.env.GEMINI_MODELS || 'gemini-flash-latest,gemini-2.5-flash,gemini-flash-lite-latest').split(',');
  let last = '';
  for (const m of models) {
    const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${m}:generateContent`, {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
      body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }],
        generationConfig: { temperature: 0.2, maxOutputTokens: 16384, responseMimeType: 'application/json' } })
    });
    const j = await r.json().catch(() => ({}));
    const c = j?.candidates?.[0] || {};
    const t = (c.content?.parts || []).map(p => p.text || '').join('').trim();
    if (r.ok && t && c.finishReason === 'STOP') { try { return JSON.parse(t); } catch { last = `${m}: 回傳不是 JSON`; continue; } }
    last = `${m}: HTTP ${r.status} ${c.finishReason || ''} ${j?.error?.message || ''}`.slice(0, 300);
  }
  fail('Gemini 沒有可用的回應（' + last + '）');
}

const pick = await ask(`你要在一個程式 repo 裡完成以下任務。先只選出需要修改的檔案（最多 3 個；要新增檔案就寫新檔名）。
這個 repo 的規則（選檔時要遵守，例如有些檔是自動產生的、不能直接改）：
${rules}
回 JSON：{"files":["路徑", ...]}
任務：
${task}

repo 檔案清單：
${files.join('\n')}`);
const chosen = (pick.files || []).slice(0, 3);
if (!chosen.length) fail('Gemini 沒有選到要改的檔案');

const shown = chosen.map(f => `===== ${f} =====\n${fs.existsSync(f) ? fs.readFileSync(f, 'utf8') : '（新檔案，目前不存在）'}`).join('\n\n');
const res = await ask(`你要在一個程式 repo 裡完成以下任務。遵守規則：
${rules}

任務：
${task}

只用「找這段 → 換成這段」的方式修改，不要整份重寫。回 JSON：
{"edits":[{"file":"路徑","search":"原檔中一字不差、而且只出現一次的一段文字（要包含足夠前後文）","replace":"換成的文字"}],"summary":"一兩句繁體中文說明改了什麼"}
新增檔案時 search 給空字串、replace 給整個檔案內容。

檔案內容：
${shown}`);

const done = [], bad = [];
for (const e of res.edits || []) {
  if (!e || typeof e.file !== 'string' || e.file.startsWith('.github/') || e.file.includes('..')) { bad.push(`${e && e.file}：不允許的路徑`); continue; }
  if (!e.search) {
    if (fs.existsSync(e.file)) { bad.push(`${e.file}：檔案已存在，不能整份覆蓋`); continue; }
    fs.mkdirSync(e.file.split('/').slice(0, -1).join('/') || '.', { recursive: true });
    fs.writeFileSync(e.file, e.replace || ''); done.push(e.file + '（新增）'); continue;
  }
  if (!fs.existsSync(e.file)) { bad.push(`${e.file}：檔案不存在`); continue; }
  const src = fs.readFileSync(e.file, 'utf8');
  const n = src.split(e.search).length - 1;
  if (n !== 1) { bad.push(`${e.file}：要找的原文出現 ${n} 次（要剛好 1 次）`); continue; }
  fs.writeFileSync(e.file, src.replace(e.search, () => e.replace ?? '')); done.push(e.file);
}
const summary = `${res.summary || '（無說明）'}\n\n改了：${done.join('、') || '無'}${bad.length ? '\n沒套用：' + bad.join('；') : ''}`;
fs.writeFileSync('/tmp/gemini-summary.txt', summary);
if (bad.length && !done.length) fs.writeFileSync('/tmp/gemini-error.txt', bad.join('；'));
console.log(summary);
