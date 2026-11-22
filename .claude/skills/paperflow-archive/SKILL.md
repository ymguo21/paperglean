---
name: paperflow-archive
description: Archive a paper as a local Markdown note for later Notion import when the user asks to save or archive it in a PaperFlow deep-read conversation.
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
- Keep source locations such as “Section 3” or “Table 1.” Keep Mermaid
  diagrams in fenced `mermaid` code blocks. Describe each inline SVG or HTML
  visual in one sentence in place of the visual.
- Use plain Markdown with headings, lists, simple tables, fenced code and
  `$$` math. Omit raw HTML and YAML frontmatter.

From the PaperFlow repository root, pass only the Markdown body on stdin to
`uv run paperflow --user <user_id> deep-read archive <ref>`. Use a quoted
here-document delimiter if writing the body in a shell command so the shell
preserves Markdown and math. PaperFlow reads the metadata for this card,
generates the frontmatter, and replaces the existing file if the paper was
already archived. Show the user the path the command prints.
