// 只抓「一定是錯」的問題；不抓未定義變數（GAS 多檔共用全域、網頁用 CDN 全域）
export default [{
  files: ['**/*.js', '**/*.gs'],
  languageOptions: { ecmaVersion: 2022, sourceType: 'script' },
  rules: {
    'no-dupe-keys': 'error', 'no-redeclare': 'error', 'no-func-assign': 'error',
    'no-const-assign': 'error', 'no-dupe-else-if': 'error', 'use-isnan': 'error',
    'valid-typeof': 'error', 'no-unsafe-finally': 'error', 'no-duplicate-case': 'error',
    'no-dupe-args': 'error', 'no-dupe-class-members': 'error'
  }
}];
