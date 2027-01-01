import assert from 'node:assert/strict';
import { access, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import minifyDist from './minify-dist.mjs';

// Runs the integration on a scratch `dist/` and returns what it wrote.
async function build(files, { trailingSlash = true } = {}) {
  const dist = await mkdtemp(join(tmpdir(), 'rustcv-minify-'));
  try {
    await mkdir(join(dist, 'wasm'));
    for (const [name, content] of Object.entries(files)) await writeFile(join(dist, name), content);
    await minifyDist().hooks['astro:build:done']({
      dir: pathToFileURL(trailingSlash ? `${dist}/` : dist),
      logger: { info() {} },
    });
    const out = {};
    for (const name of Object.keys(files)) {
      const path = join(dist, name);
      out[name] = await access(path).then(() => readFile(path, 'utf8'), () => null);
    }
    return out;
  } finally {
    await rm(dist, { recursive: true, force: true });
  }
}

const page = async (html) => (await build({ 'index.html': html }))['index.html'];

test('reads the type and src attributes, not data-type and data-src', async () => {
  const data = '<script data-type="text/javascript" type="application/ld+json">{ "a": 1 }</script>';
  assert.equal(await page(data), data);
  assert.equal(
    await page('<script data-src="x.js">const a = 1;\nconsole.log( a );</script>'),
    '<script data-src="x.js">const a=1;console.log(1);</script>'
  );
  const external = '<script SRC="x.js">  fallback ( )  </script>';
  assert.equal(await page(external), external);
});

test('minifies a script that has HTML in a string without changing the string', async () => {
  const out = await page('<script>\n  show( "<code>x</code>", "<pre>y</pre>", "<!-- z -->" );\n</script>');
  assert.equal(out, '<script>show("<code>x</code>","<pre>y</pre>","<!-- z -->");</script>');
});

test('leaves commented-out scripts and styles alone', async () => {
  const html = '<!-- <script>not js (</script> <style>a {</style> -->';
  assert.equal(await page(html), html);
});

test('keeps the newlines inside a template literal', async () => {
  const out = await page('<script>\n  show( `<div>\n  <p>a</p>\n</div>` );\n</script>');
  assert.equal(out, '<script>show(`<div>\n  <p>a</p>\n</div>`);</script>');
});

test('keeps preformatted text and collapses newlines around the rest', async () => {
  const out = await page(
    '<body>\n  <div>\n  <pre>\n  <b>a</b>\n\n<div>\n</pre></div>\n  <style>\n  a { color: red }\n</style>\n  <!-- c -->\n  <div>\n  </div>\n</body>'
  );
  assert.equal(
    out,
    '<body><div>\n  <pre>\n  <b>a</b>\n\n<div>\n</pre></div><style>a{color:red}</style><!-- c --><div></div></body>'
  );
});

test('finds wasm/ with and without a trailing slash on dir', async () => {
  for (const trailingSlash of [true, false]) {
    const out = await build(
      { 'wasm/demo.js': '// Adds one.\nexport function add(n) {\n  return n + 1;\n}\n', 'wasm/demo.d.ts': 'export function add(n: number): number;\n' },
      { trailingSlash }
    );
    assert.deepEqual(out, { 'wasm/demo.js': 'function r(n){return n+1}export{r as add};', 'wasm/demo.d.ts': null });
  }
});
