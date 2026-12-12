# Visuals

Read this whenever you show an SVG, in an explanation or a follow-up.

Show each SVG as an Orca inline visual: write one complete HTML file holding the `<svg>` into the folder named by `ORCA_CHAT_SCRATCH_DIR`, with a new file name such as `fig-geometry-3f2a.html` (letters, digits, `.`, `_`, `-`; under 512 KB; inline styles; no network requests; no `100vh`), then put `::orca-visual{file="<name>.html" title="<short title>"}` on its own line, outside any code block, where the figure belongs.
Color with Orca's theme variables and a fallback, such as `var(--foreground,#171717)` and `var(--chart-1,#2563eb)`, and never redefine them on `:root`.
When `ORCA_CHAT_SCRATCH_DIR` is unset or not writable, put the `<svg>` inline instead.
