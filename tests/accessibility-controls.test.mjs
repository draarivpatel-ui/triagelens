import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const CSS = readFileSync(new URL('../styles.css', import.meta.url), 'utf8');
const HTML = readFileSync(new URL('../index.html', import.meta.url), 'utf8');

test('favicon is an embedded SVG rather than a missing network resource', () => {
  const icon = /<link\b[^>]*\brel="icon"[^>]*>/.exec(HTML);
  assert.ok(icon, 'favicon link is missing');
  const href = /\bhref="([^"]+)"/.exec(icon[0])[1];
  assert.match(href, /^data:image\/svg\+xml,/);
  const svg = decodeURIComponent(href.slice(href.indexOf(',') + 1));
  assert.match(svg, /<svg\b[^>]*xmlns='http:\/\/www\.w3\.org\/2000\/svg'/);
  assert.match(svg, /<\/svg>$/);
});

test('meta CSP permits the local favicon without unsupported frame-ancestors', () => {
  const meta = /<meta\s+http-equiv="Content-Security-Policy"[^>]+>/.exec(HTML);
  assert.ok(meta, 'CSP meta tag is missing');
  const csp = /content="([^"]+)"/.exec(meta[0])[1];
  assert.match(csp, /img-src 'self' data:/);
  assert.match(csp, /script-src 'self'/);
  assert.match(csp, /connect-src 'none'/);
  assert.doesNotMatch(csp, /\bframe-ancestors\b|unsafe-inline|unsafe-eval/i);
});

test('judge demo is a non-submit button with a polite proof live region', () => {
  const button = /<button\b[^>]*\bid="demo-hidden"[^>]*>/.exec(HTML);
  const proof = /<aside\b[^>]*\bclass="hero-panel"[^>]*>/.exec(HTML);
  assert.ok(button, 'judge demo button is missing');
  assert.ok(proof, 'judge proof card is missing');
  assert.match(button[0], /\btype="button"/);
  assert.match(proof[0], /\baria-live="polite"/);
  assert.match(proof[0], /\brole="status"/);
});

test('case grid can shrink below 290px inside narrow mobile sections', () => {
  const rule = /\.case-grid\s*\{([^}]+)\}/.exec(CSS)[1];
  assert.match(rule, /grid-template-columns:\s*repeat\(auto-fill,\s*minmax\(min\(100%,\s*290px\),\s*1fr\)\)/);
});

test('wide audit tables scroll locally and certificate hashes wrap', () => {
  assert.match(CSS, /\.table-wrap\s*\{[^}]*overflow-x:\s*auto/);
  assert.match(CSS, /\.cert-hash-line code\s*\{[^}]*word-break:\s*break-all/);
});

test('interactive control borders use the high contrast control line token', () => {
  assert.match(CSS, /--control-line: #657764;/);
  assert.match(CSS, /html\[data-theme='dark'\][\s\S]*?--control-line: #6f8c7a;/);
  assert.match(CSS, /\.icon-button \{[\s\S]*?border: 1px solid var\(--control-line\)/);
  assert.match(CSS, /\.button\.ghost \{[^}]*border-color: var\(--control-line\)/);
  assert.match(CSS, /\.tree-details summary \{[^}]*border: 1px solid var\(--control-line\)/);
  assert.match(CSS, /\.case-card \{[^}]*border: 1px solid var\(--control-line\)/);
  assert.match(CSS, /html\[data-theme='dark'\] \.button\.primary \{ background: #0d4a3b; color: #eaf0ea; border-color: var\(--control-line\); \}/);
  const inputBlock = CSS.slice(CSS.indexOf('.select, .number-input {'), CSS.indexOf('.select:focus-visible'));
  assert.match(inputBlock, /border: 1px solid var\(--control-line\)/);
});

test('mobile interactive controls reserve a 44px touch height', () => {
  const start = CSS.indexOf('@media (max-width: 720px)');
  assert.notEqual(start, -1);
  const mobile = CSS.slice(start, CSS.indexOf('@media', start + 1) === -1 ? CSS.length : CSS.indexOf('@media', start + 1));
  assert.match(mobile, /\.icon-button \{ width: 44px; height: 44px; \}/);
  assert.match(mobile, /\.button, \.button\.small \{ min-height: 44px; \}/);
  assert.match(mobile, /\.select, \.number-input \{ min-height: 44px; \}/);
  assert.match(mobile, /\.range \{ min-height: 44px; \}/);
  assert.match(mobile, /\.check-line\.check-line \{ min-height: 44px; align-items: center; \}/);
  assert.match(mobile, /\.tree-details summary \{ min-height: 44px; \}/);
});

test('mobile topbar wraps privacy and theme controls inside the viewport', () => {
  const start = CSS.indexOf('@media (max-width: 720px)');
  assert.notEqual(start, -1);
  const mobile = CSS.slice(start, CSS.indexOf('@media', start + 1) === -1 ? CSS.length : CSS.indexOf('@media', start + 1));
  assert.match(mobile, /\.topbar \{ padding: 12px 16px; flex-wrap: wrap; row-gap: 8px; \}/);
  assert.match(mobile, /\.topbar-right \{ margin-left: auto; \}/);
});
