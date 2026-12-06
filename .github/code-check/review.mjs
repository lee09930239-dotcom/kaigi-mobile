// PR 時請 Gemini 看改動、找明顯 bug，結果寫成 PR 留言。沒有 GEMINI_API_KEY 就跳過（不算失敗）。
// 金鑰放在 repo 的 Settings → Secrets and variables → Actions → GEMINI_API_KEY。
import { execSync } from 'node:child_process';
import fs from 'node:fs';

const key = process.env.GEMINI_API_KEY;
if (!key) { console.log('沒有設定 GEMINI_API_KEY，略過 AI 審查'); process.exit(0); }
const base = process.env.BASE_SHA;
let diff = execSync(`git diff ${base}...HEAD -- . ":(exclude).github/code-check" ":(exclude)*.png" ":(exclude)*.jpg"`,
  { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
if (!diff.trim()) process.exit(0);
const MAX = 60000; // 約 2 萬 token，免費額度內
const cut = diff.length > MAX;
if (cut) diff = diff.slice(0, MAX);
const check = fs.existsSync('code-check-report.md') ? fs.readFileSync('code-check-report.md', 'utf8') : '';

const prompt = `你是程式審查員。以下是一個 PR 的 diff（Google Apps Script / 網頁 JavaScript / Python）。
只列出「確定會出錯」的問題：語法或邏輯錯誤、會丟例外、資料被洗掉、檔案被截斷、金鑰或個人姓名被寫死在程式裡。
不要列風格、命名、建議重構。最多 5 點，每點一行：「檔案:大約行號 — 問題 — 怎麼修」。
沒有確定的問題就只回「沒看到明顯問題」。用繁體中文，全部不超過 300 字。
${cut ? '（diff 太長，只給前段。）' : ''}
自動語法檢查結果：${check.trim() || '（無）'}

${diff}`;

const models = (process.env.GEMINI_MODELS || 'gemini-flash-latest,gemini-flash-lite-latest,gemini-2.5-flash').split(',');
let text = '', used = '', lastErr = '';
for (const m of models) {
  const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${m}:generateContent`, {
    method: 'POST', headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
    body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }], generationConfig: { temperature: 0.2, maxOutputTokens: 2048 } })
  });
  const j = await r.json().catch(() => ({}));
  text = j?.candidates?.[0]?.content?.parts?.map(p => p.text || '').join('').trim() || '';
  if (r.ok && text) { used = m; break; }
  lastErr = `${m}: HTTP ${r.status} ${j?.error?.message || ''}`.slice(0, 300);
}
if (!text) { console.log('Gemini 沒有回應：' + lastErr); process.exit(0); }
const body = `### 🤖 Gemini 審查（${used}）\n\n${text}\n\n<sub>自動產生，僅供參考；合併前仍由 Claude／你確認。</sub>`;
fs.writeFileSync('gemini-review.md', body);
console.log(body);
