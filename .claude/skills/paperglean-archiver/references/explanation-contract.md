# Explanation Contract

This file owns the labels and layout of a complete paper explanation.
Paper Explainer writes them and Paper Archiver reads them; how to explain each part belongs to Paper Explainer.
Labels and headings stay in English; the text after them follows the output language.

## Header

A complete explanation opens with exactly these four lines:

```markdown
**Paper:** <title> · <venue> <year> · <full-text url>
**Authors:** <authors>
**Version:** <version read and its review status>
**Type:** <classification> (<profile>) · **Topic:** <topic>
```

- `<title>`: the verified paper title, copied exactly.
- `<authors>`: up to three authors as the paper prints them and in its order, followed by `et al.` when there are more.
- `<venue>`: the accepting venue; for a paper without a public acceptance, the host of the version read, such as `arXiv`, `bioRxiv` or `OpenReview`.
- `<year>`: four digits.
- `<full-text url>`: a bare direct PDF URL when one exists, otherwise the page the full text was read from; `Local` for an uploaded file.
- `<version read and its review status>`: the version read, saying whether it is the published version or a preprint, and its review status, for example `Genome Biology 2026, published version, peer-reviewed`, `arXiv v2 (2026-03-01), preprint, not peer-reviewed` or `ICLR 2027 submission, under review as of 2026-11-27`.
  When a published version exists but only a preprint could be read, say so.
- `<profile>`: `ml` or `ai4bio`.
- `<classification>`: one contribution type from that profile.
- `<topic>`: the research area the paper's main problem belongs to, named the way surveys, workshops and textbooks name it.
  Name the problem the paper addresses, not the method it resembles or its own method name.
  Pick the level that has its own surveys or workshops and gathers a steady stream of papers, such as `In-Context Learning`, `Model Merging` or `Single-Cell Perturbation Prediction`.
  Write two to five English words in title case.
- Write `Unknown` for any metadata value you could not establish.

## Sections

After the header come these headings, exactly once and in this order:

1. `## Takeaway`
2. `## Background`
3. `## Core Idea`
4. `## How It Works`
5. `## Results`
6. `## Assessment`
7. `## Where to Go Next`

`## Assessment` has this layout, ending with the score line:

```markdown
**Importance:** <high|medium|low> — <reason, naming the closest prior work>
**Evidence:** <strong|adequate|limited> — <reason, from the core checks>

- <caveat that changes how far to trust the main claim>
- **Would fail if:** <the observation or condition that would overturn the main claim>

<one sentence separating what the paper proves or measures from what the authors read into it>

**Score:** <1-5>/5 — <reason>
```

- Write zero to three caveat bullets, then the `**Would fail if:**` bullet.
- `**Importance:**` and `**Evidence:**` values stay in English.

## Visuals and math

- A diagram you draw is a fenced `mermaid` block, an `::orca-visual{…}` line whose HTML file holds one `<svg>`, or, outside Orca, one complete `<svg>…</svg>` element on its own lines.
- A figure from the paper is a Markdown image link to the figure's address in the paper, such as its arXiv HTML image.
- The line directly below each visual is its one-line caption, beginning with `Figure:`.
- Write inline math as `$x$` and display math between two lines that hold only `$$`.

## Completeness and selection

An explanation is complete when it has the header, all seven headings in order and the score line.
Focused follow-up answers carry none of these labels, except a changed score as `**Score:** <old> → <new> — <reason>`.
When a conversation holds several complete explanations of the same paper, the latest one is current.
