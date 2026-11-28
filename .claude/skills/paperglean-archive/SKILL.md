---
name: paperglean-archive
description: Save a PaperGlean deep read as a local Markdown note (the explanation verbatim, discussion notes and any idea card) when the user asks to save or archive the paper in a deep-read conversation whose first message carries a card Ref and User ID. Writes a file under user/<user_id>/archive/, not to Notion.
---

When the user asks to archive this paper, use the card reference and user ID
from the conversation's first message. The note copies finished work: never
rewrite, summarize, translate, or re-judge the explanation or the idea card.
The only text you write is the discussion notes.

## Select

- **Explanation:** the latest complete explanation in the conversation: it opens
  with the `**Paper:**`, `**Authors:**`, `**Version:**`, and `**Type:**` header
  lines, has the headings `## Takeaway`, `## Background`, `## Core Idea`,
  `## How It Works`, `## Evidence`, `## What Is Established`, and
  `## Where to Go Next` once each in that order, and ends
  `## What Is Established` with the `**Score:**` line.
  Without one, write nothing and say a complete explanation is needed first.
- **Discussion notes:** what the discussion after that explanation established
  about this paper (rules below).
- **Idea card:** the latest version of an idea card in the conversation, such as
  one from an idea-development skill; when there are several distinct ideas and
  the user names none, ask which. Without a card, the note has no idea card.

## Build the note

1. The explanation verbatim, from its header lines through
   `## Where to Go Next`. Do not reword, reorder, shorten, or extend it.
2. `## Discussion notes`, when there is at least one qualifying item. Write in
   the conversation's language with these English labels:

   ```markdown
   ## Discussion notes

   - **Correction:** The explanation said the bound needs bounded features; the discussion established that sub-Gaussian features suffice (Appendix B, Lemma 3).
   - **Insight:** The proof works because the self-attention update reduces to one preconditioned gradient step (Section 4.2).
   - **Score:** 4 → 3 — every main result comes from a single seed (Table 2).
   ```

   - A `**Correction:**` states what the explanation said and what the
     discussion established instead.
   - An `**Insight:**` records an understanding of the paper that the
     discussion reached and the explanation lacks.
   - A `**Score:**` item appears only when the discussion explicitly gave a new
     score, as `old → new — reason`.
   - End each item with the paper location it rests on; an item that rests only
     on the discussion ends with `(per discussion, not checked against the
     paper)`.
   - A visual drawn in the discussion follows the item it clarifies, with its
     `Figure:` caption line.
   - Leave out idea proposals and speculation about future work (they belong to
     the idea card), any recap of questions and answers, anything the
     explanation already says, and analysis the discussion did not reach.
3. `## Idea card`, when there is a card: each field in card order as
   `### <Field>` followed by its content verbatim, starting with `### Title` and
   including `### Verdict`, whose content starts with the verdict label (e.g.,
   `main pursue`, `de-risk first`, `watch`, `reject`). Leave out the `Changes`
   field.

Keep visuals where they are: Mermaid as fenced `mermaid` blocks, each SVG as one
complete `<svg>…</svg>` element on its own lines, and the paper's figures as
Markdown image links to the paper's own address, each followed by its `Figure:`
caption line. Keep `$...$` and `$$` math as written. Omit other raw HTML and
YAML frontmatter.

## Save

From the PaperGlean repository root, pass the note on stdin to
`uv run paperglean --user <user_id> deep-read archive <ref>`, using a quoted
here-document delimiter so the shell preserves Markdown and math.

- If the command says the note breaks the layout, fix what it names from the
  conversation (never invent content) and run it again.
- If it says the note already exists, tell the user that replacing it discards
  the saved note, its figures, and any edits made to them, and rerun with
  `--replace` only after they confirm.

PaperGlean checks the layout, adds frontmatter from the card's database record
and the explanation (version, classification, topic, final score, status from
the idea card's verdict or `Read`, and the Takeaway as summary), and saves each
SVG as a file beside the note. Report the printed path, the final score and
status, and the number of discussion notes and figures.
