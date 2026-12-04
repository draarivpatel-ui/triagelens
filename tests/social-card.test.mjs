import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const root = new URL('../', import.meta.url);
const html = readFileSync(new URL('index.html', root), 'utf8');
const imageUrl = 'https://aariv.xyz/triagelens/docs/og-image.png';

function metaContent(kind, name) {
  const tag = html.match(new RegExp(`<meta\\b(?=[^>]*\\b${kind}="${name}")[^>]*>`, 'i'));
  const content = tag && tag[0].match(/\bcontent="([^"]+)"/i);
  return content && content[1];
}

test('social preview card points at the committed 1200x630 PNG', () => {
  assert.equal(metaContent('property', 'og:image'), imageUrl);
  assert.equal(metaContent('name', 'twitter:image'), imageUrl);
  assert.equal(metaContent('name', 'twitter:card'), 'summary_large_image');
  assert.equal(metaContent('property', 'og:image:width'), '1200');
  assert.equal(metaContent('property', 'og:image:height'), '630');

  const png = readFileSync(new URL('docs/og-image.png', root));
  assert.deepEqual([...png.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
  assert.equal(png.toString('ascii', 12, 16), 'IHDR');
  assert.equal(png.readUInt32BE(16), 1200);
  assert.equal(png.readUInt32BE(20), 630);
});
