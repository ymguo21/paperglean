# Archive Contract

This file owns what an archive holds: the page's properties, topic, body, discussion notes, idea and placeholder pages, the Markdown note, and how earlier archives are handled.
The explanation contract owns the labels this file reads; the idea card file owns the card fields; the storage file owns where the page, the note and the topic pool live.
The archive script implements the properties, body, figures, writes and verification below; the rules that need judgment are the agent's.

## Properties

| Property | Type | Value |
| --- | --- | --- |
| Title | title | The title from the `**Paper:**` line |
| Venue | select | The venue from the `**Paper:**` line |
| Year | select | The year from the `**Paper:**` line |
| PDF URL | url | The full-text URL from the `**Paper:**` line when it is an http(s) URL; empty for `Local` or `Unknown` |
| Classification | select | The classification from the `**Type:**` line |
| Topic | relation | The topics-database entry for the topic chosen from the `**Topic:**` value under Topic |
| Summary | text | The text of `## Takeaway`, verbatim |
| Score | number | The final score from the `**Score:**` lines |
| Status | status | The idea card's verdict; `Read` without a card |

The final score is the last `**Score:**` item in the discussion notes, or the explanation's score line when the notes change no score.
Venue or Year stays empty when its value is `Unknown`; a new Venue or Year value becomes a new select option.

## Topic

The topic pool is the user's vocabulary of research areas, kept where the storage file says; each entry has a Name, a Scope, Aliases and a Source.
It grows only through entries the user confirms.
Link the archive to exactly one entry for the explanation's `**Topic:**` value:

1. When an entry's Name or one of its Aliases equals the value, ignoring case, link that entry.
2. Otherwise, when the paper's main problem is an instance of an entry's Scope, link that entry.
   When several fit, choose the most specific, and prefer the entry whose problem the paper addresses over one whose method it resembles.
3. Otherwise, propose a new entry and ask before writing anything.
   The proposal gives the Name, taken from the `**Topic:**` value unless that value breaks the explanation contract's naming rules; a Scope sentence; Aliases; a Source, meaning a survey, workshop, textbook chapter or standard classification that uses the name, with its link; and the closest existing entries with the difference from each.
   The user accepts it, renames it, or picks an existing entry instead.
   Create the entry only after acceptance, under the user's name when they rename it.

When the user maps the value to an existing entry, offer to add the value to that entry's Aliases, and add it only on confirmation.
Never create, rename, merge or edit an entry without the user's confirmation.
When the value is `Unknown`, leave Topic empty and say so in the report.

## Controlled properties

The destination must already contain the eight contribution types as Classification options, a Topic relation to the topics database, and these Status values: `Read`, `main pursue`, `exploratory pursue`, `strong backup`, `wildcard`, `de-risk first`, `collaboration-dependent`, `watch`, `reject`.
Setup checks them; a write rejected for a missing option is an actionable failure that names the option.

## Page body

The body is the selected explanation verbatim, from its header lines through `## Where to Go Next`, then the discussion notes when there are any.
Only the form changes: display formulas get `$$` lines of their own, inline formulas are written `$x$`, and each drawn SVG becomes an uploaded image at its position with its `Figure:` line as the caption.
Mermaid blocks stay code blocks and image links to the paper's figures stay linked images, each followed by its caption line.

## Discussion notes

The notes record what the discussion after the selected explanation established about this paper.
Write them in the conversation's output language with these English labels:

```markdown
## Discussion notes

- **Correction:** The explanation said the bound needs bounded features; the discussion established that sub-Gaussian features suffice (Appendix B, Lemma 3).
- **Insight:** The proof works because the self-attention update reduces to one preconditioned gradient step (Section 4.2).
- **Score:** 4 → 3 — every main result comes from a single seed (Table 2).
```

- A `**Correction:**` states what the explanation said and what the discussion established instead.
- An `**Insight:**` records an understanding of the paper that the discussion reached and the explanation lacks.
- A `**Score:**` item appears only when the discussion explicitly gave a new score, such as the user's own score, with the reason given there.
- End each item with the paper location it rests on; an item that rests only on the discussion, unchecked against the paper, ends with `(per discussion, not checked against the paper)`.
- A visual drawn in the discussion follows the item it clarifies, with its caption line.
- Leave out idea proposals and speculation about future work, which belong to the idea card, along with any recap of questions and answers, anything the explanation already says, and any analysis the discussion did not reach.

Without a qualifying item, omit the section.

## Idea page

With an idea card, create one child page of the main page titled with the card's `Title`.
Write the card's fields in card order, each as a `### <Field>` heading followed by its content verbatim, except `Title`, which names the page, and `Changes`, which is not archived.
The main page's Status is the verdict label from the card's `Verdict` field.
Without a card, create no idea page.

## Placeholder page

To file an idea card without an explained paper, create a placeholder page for its key paper:

1. Choose the paper in the card's `Closest work` that the idea most directly builds on or must beat; on a tie, choose the paper its mechanism or baseline depends on, and follow an explicit user choice.
2. Verify the title, venue, year and full-text URL from a primary source such as arXiv, the DOI resolver, OpenReview or the publisher; when the identity cannot be verified, report an actionable failure instead of inventing metadata.
3. The page carries only the Title, Venue, Year, PDF URL and Status properties, with Topic empty, and this single body line: `Placeholder paper: this page was created to archive an idea; the paper has not been explained with Paper Explainer.`
4. Name the chosen paper and the reason for the choice in the report.

## Markdown note

When the storage file names a folder, the archive is also a Markdown note there, named from the title in lowercase words joined by hyphens.
It opens with YAML frontmatter holding `title`, `authors`, `venue`, `year`, `pdf_url`, `version`, `classification`, `profile`, `topic`, `score`, `status`, `idea`, `summary` and `archived`, each left out when empty.
The body is the archive file as written, without the page's conversions; each drawn SVG is saved beside the note as `<name>-figure-<n>.svg` and linked in its place, above its `Figure:` line.
With an idea card, `## Idea card` follows, holding the card's fields as `### <Field>` sections in card order from `Title`, without `Changes`.

## Earlier archives

An earlier archive is a page whose Title equals the title exactly and, when both have one, whose PDF URL equals it.
With a match, name the matching pages and ask whether to update one or create a new page; before an update, warn that it replaces the page's body and properties and discards edits made in Notion.
An update replaces the idea page when the conversation has a card; otherwise it keeps the existing idea page and its Status.
An earlier note is the note of the same name in the folder; replace it only after the user confirms, warning that this discards edits made to it.
