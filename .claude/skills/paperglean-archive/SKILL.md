---
name: paperglean-archive
description: Archive a paper as a local Markdown note for later Notion import when the user asks to save or archive it in a PaperGlean deep-read conversation.
---

When the user asks to archive this paper, use the card reference and user ID
from the conversation's first message. Write one distilled note in the
conversation's language, using the explanation and discussion so far. Omit the
transcript and any question-by-question recap.

- State the takeaway. Explain the core idea through its worked example, then
  describe how the method, construction or proof works.
- Summarize the evidence and its limits. Distinguish what the paper establishes
  from its interpretations, open questions and claims it leaves unsupported.
- Include insights, refinements and corrections that arose from the user's
  questions or the discussion. Credit them to the discussion.
- Keep source locations such as “Section 3” or “Table 1.” Keep the visuals
  that still serve the note: Mermaid diagrams in fenced `mermaid` code blocks,
  each SVG as one complete `<svg>…</svg>` element on its own lines, and the
  paper's own figure panels as Markdown image links to the figure's address
  in the paper, with the source credited. Put a one-line caption after each visual.
- Use plain Markdown with headings, lists, simple tables, fenced code and
  `$$` math. Omit other raw HTML and YAML frontmatter.

From the PaperGlean repository root, pass only the Markdown body on stdin to
`uv run paperglean --user <user_id> deep-read archive <ref>`. Use a quoted
here-document delimiter if writing the body in a shell command so the shell
preserves Markdown and math. PaperGlean reads the metadata for this card,
generates the frontmatter, saves each SVG as a file beside the note and links
it as an image, and replaces the existing note and figures if the paper was
already archived. Show the user the path the command prints.
