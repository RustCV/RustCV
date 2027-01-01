import { readdir, readFile, stat, unlink, writeFile } from 'node:fs/promises';
import { extname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
// Provided transitively by Astro/Vite (pinned in website/package-lock.json).
import { transform } from 'esbuild';

const JS_SCRIPT_TYPES = new Set([
  '',
  'text/javascript',
  'application/javascript',
  'module',
]);

const BLOCK_TAGS =
  'html|head|body|meta|link|title|script|style|div|section|article|aside|nav|main|header|footer|h[1-6]|p|ul|ol|li|dl|dt|dd|table|thead|tbody|tfoot|tr|th|td|colgroup|col|figure|figcaption|blockquote|hr|form|fieldset|legend|select|option|optgroup|details|summary|dialog|template';

const COLLAPSE_BEFORE_BLOCK = new RegExp(`>\\s*\\n\\s*(?=<\\/?(?:${BLOCK_TAGS})\\b)`, 'gi');
const COLLAPSE_AFTER_BLOCK = new RegExp(`(<\\/?(?:${BLOCK_TAGS})\\b[^>]*>)\\s*\\n\\s*(?=<)`, 'gi');

async function collectFiles(dir) {
  const entries = await readdir(dir, { withFileTypes: true });
  const results = [];
  for (const entry of entries) {
    const fullPath = join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...(await collectFiles(fullPath)));
    } else if (entry.isFile()) {
      results.push(fullPath);
    }
  }
  return results;
}

// Comments, scripts, styles and verbatim blocks, whichever starts first. What is
// inside one of them is its content, even if it looks like another one.
const RAW_BLOCKS =
  /<!--([\s\S]*?)-->|<(script|style)(\b[^>]*)>([\s\S]*?)<\/\2>|<(pre|code|textarea)\b[^>]*>[\s\S]*?<\/\5>/gi;

function parseAttributes(attrs) {
  const parsed = new Map();
  for (const [, name, double, single, bare] of attrs.matchAll(
    /([^\s"'>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g
  )) {
    const key = name.toLowerCase();
    if (!parsed.has(key)) parsed.set(key, double ?? single ?? bare ?? '');
  }
  return parsed;
}

async function replaceAsync(input, regex, asyncFn) {
  const matches = [];
  input.replace(regex, (...args) => {
    matches.push(args);
    return args[0];
  });
  if (matches.length === 0) return input;

  const replacements = await Promise.all(matches.map((args) => asyncFn(...args)));
  let idx = 0;
  return input.replace(regex, () => replacements[idx++]);
}

async function minifyScript(attrs, body) {
  const attributes = parseAttributes(attrs);
  const type = (attributes.get('type') ?? '').trim().toLowerCase();
  // Skip external scripts and non-JS data blocks.
  if (attributes.has('src') || !JS_SCRIPT_TYPES.has(type) || !body.trim()) return body;

  const result = await transform(body, {
    loader: 'js',
    format: type === 'module' ? 'esm' : undefined,
    minify: true,
    legalComments: 'none',
    target: 'esnext',
  });
  const minified = result.code.trim();
  return !minified || minified.length >= body.length || /<\/script/i.test(minified) ? body : minified;
}

async function minifyStyle(body) {
  if (!body.trim()) return body;

  const result = await transform(body, {
    loader: 'css',
    minify: true,
    legalComments: 'none',
  });
  const minified = result.code.trim();
  return !minified || minified.length >= body.length || /<\/style/i.test(minified) ? body : minified;
}

async function minifyHtml(html) {
  // Choose a placeholder prefix guaranteed absent from this HTML document.
  let marker = '__RUSTCV_PRESERVE_';
  while (html.includes(marker)) {
    marker += 'X_';
  }

  // Take every raw block out before touching whitespace. Only the content of
  // comments, scripts and styles is taken out, so the newlines around their tags
  // still collapse.
  const preserved = [];
  const preserve = (content) => {
    const id = preserved.push(content) - 1;
    return `${marker}${id}__`;
  };
  let out = await replaceAsync(html, RAW_BLOCKS, async (full, comment, tag, attrs, body) => {
    if (comment !== undefined) return `<!--${preserve(comment)}-->`;
    if (tag === undefined) return preserve(full);

    const minified =
      tag.toLowerCase() === 'script' ? await minifyScript(attrs, body) : await minifyStyle(body);
    return `<${tag}${attrs}>${preserve(minified)}</${tag}>`;
  });

  // Collapse residual newlines strictly adjacent to block/structural tags so
  // inline spacing (e.g. between adjacent <a> or <span> elements) stays intact.
  out = out.replace(COLLAPSE_BEFORE_BLOCK, '>').replace(COLLAPSE_AFTER_BLOCK, '$1');

  // Restore the raw blocks.
  if (preserved.length > 0) {
    const restoreRegex = new RegExp(`${marker}(\\d+)__`, 'g');
    out = out.replace(restoreRegex, (_, idx) => preserved[Number(idx)]);
  }

  return out;
}

/**
 * Astro integration that post-minifies static build output in `dist/`:
 * - Minifies `dist/wasm/*.js` glue modules (which bypass Vite under `public/`)
 * - Strips dev-only `dist/wasm/*.d.ts` declarations from production output
 * - Minifies inline `<script>` and `<style>` blocks across all HTML pages
 * - Collapses residual newlines strictly around block-level HTML tags
 */
export default function minifyDist() {
  return {
    name: 'rustcv-minify-dist',
    hooks: {
      'astro:build:done': async ({ dir, logger }) => {
        const distDir = fileURLToPath(dir);
        const files = await collectFiles(distDir);

        let beforeBytes = 0;
        let afterBytes = 0;
        let htmlCount = 0;
        let wasmJsCount = 0;
        let removedDtsCount = 0;

        for (const file of files) {
          const rel = relative(distDir, file).replace(/\\/g, '/');

          // Remove TypeScript declarations copied from public/wasm/ (unused in production).
          if (rel.startsWith('wasm/') && rel.endsWith('.d.ts')) {
            const info = await stat(file);
            beforeBytes += info.size;
            await unlink(file);
            removedDtsCount += 1;
            continue;
          }

          // Minify wasm-bindgen JS glue copied from public/wasm/.
          if (rel.startsWith('wasm/') && extname(file) === '.js') {
            const src = await readFile(file, 'utf8');
            const srcBytes = Buffer.byteLength(src, 'utf8');
            beforeBytes += srcBytes;

            const result = await transform(src, {
              loader: 'js',
              format: 'esm',
              minify: true,
              legalComments: 'none',
              target: 'esnext',
            });
            const minified = result.code.trim();
            const outBytes = Buffer.byteLength(minified, 'utf8');
            if (outBytes < srcBytes) {
              await writeFile(file, minified, 'utf8');
              afterBytes += outBytes;
            } else {
              afterBytes += srcBytes;
            }
            wasmJsCount += 1;
            continue;
          }

          // Minify inline scripts/styles and structural whitespace in HTML pages.
          if (extname(file) === '.html') {
            const src = await readFile(file, 'utf8');
            const srcBytes = Buffer.byteLength(src, 'utf8');
            beforeBytes += srcBytes;

            const minified = await minifyHtml(src);
            const outBytes = Buffer.byteLength(minified, 'utf8');
            if (outBytes < srcBytes) {
              await writeFile(file, minified, 'utf8');
              afterBytes += outBytes;
            } else {
              afterBytes += srcBytes;
            }
            htmlCount += 1;
          }
        }

        const savedBytes = beforeBytes - afterBytes;
        const pct = beforeBytes > 0 ? ((savedBytes / beforeBytes) * 100).toFixed(1) : '0.0';
        logger.info(
          `Minified ${htmlCount} HTML + ${wasmJsCount} WASM JS files (removed ${removedDtsCount} .d.ts): saved ${(savedBytes / 1024).toFixed(1)} KiB (-${pct}%)`
        );
      },
    },
  };
}
