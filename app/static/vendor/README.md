# Vendored browser libraries

Served from `/static/vendor/`, so the UI loads no third-party script at runtime (no CDN, no SRI to maintain).
Files are copied unmodified from the npm tarballs except for the dropped `sourceMappingURL` line (the `.map`
files are not vendored); the license header at the top of each file is kept.

| File | Package | Version | Tarball file | License |
| --- | --- | --- | --- | --- |
| `marked.umd.js` | [marked](https://www.npmjs.com/package/marked) | 18.4.1 | `lib/marked.umd.js` | MIT (`LICENSE.marked`) |
| `purify.min.js` | [dompurify](https://www.npmjs.com/package/dompurify) | 3.5.1 | `dist/purify.min.js` | MPL-2.0 or Apache-2.0 (`LICENSE.dompurify`) |

Both are UMD builds that set `window.marked` / `window.DOMPurify` when loaded with a plain `<script>`.

To upgrade, download the new tarball, check it against the registry's `dist.integrity`, and copy the same file:

```bash
v=$(npm view dompurify version)
curl -sO "https://registry.npmjs.org/dompurify/-/dompurify-$v.tgz" && tar xzf "dompurify-$v.tgz"
sed '/^\/\/# sourceMappingURL=/d' package/dist/purify.min.js > app/static/vendor/purify.min.js
```

Then update the versions here and in the `<script>` comment in `index.html`.
