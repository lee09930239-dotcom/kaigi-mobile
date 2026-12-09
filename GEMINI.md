# 給 Gemini 的規則（kaigi-mobile）

- 只改這次任務需要的地方，不要重排、重新格式化沒動到的程式碼。
- 一次只改指定的函式或區塊；不要整份檔案重寫（輸出太長會被截斷，檔案會壞掉）。
- 不要寫死任何人名、公司內部資料或金鑰。GAS 的金鑰一律放「指令碼屬性」（PropertiesService）。
- 改了畫面或行為時，把該工具的版本號加一（找檔案裡的版本號，例如 VERSION、BUILD、version.json）。
- 不要改 `.github/` 底下的檔案。
- 改完用一兩句繁體中文說明改了什麼。

## 這個 repo
- `index.html`＝KaigiNote 手機版。
- `pc/meeting.py`＝客戶版電腦工具：改了要把檔案開頭的 BUILD 和 `pc/version.json` 一起改成新版號（YYYY-MM-DDx）。檔案很大，只改指定函式。
