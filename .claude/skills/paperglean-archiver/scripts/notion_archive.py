#!/usr/bin/env python3
"""File a Paper Explainer explanation, its discussion notes and an idea card in Notion,
in a Markdown note, or both.

The script owns every deterministic step of archiving, so the agent only decides what
to archive and which topic it belongs to:

  setup   check the token, resolve the archive and topics databases, pin their IDs
  plan    validate and normalize the archive file, read properties, find earlier
          archives and topics; writes <file>.plan.json and prints a short summary
  commit  write the Markdown note, create or update the page in one markdown write,
          place SVG figures, create the idea page, verify the result and print one
          JSON report

It talks to the Notion REST API (Notion-flavored Markdown, markdown_version v2) with the
token in the configuration file, and uses only the standard library.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

NOTION_API = "https://api.notion.com/v1"
NOTION_VERSION = "2026-03-11"
REFERENCES = Path(__file__).resolve().parent.parent / "references"

SECTIONS = ["Takeaway", "Background", "Core Idea", "How It Works", "Results", "Assessment", "Where to Go Next"]
NOTES_HEADING = "Discussion notes"
NOTE_LABELS = ("Correction", "Insight", "Score")
CLASSIFICATIONS = [
    "Theory", "Method", "Empirical analysis", "Infrastructure",
    "Computational method", "Foundation model", "Evaluation study", "Resource", "Biological discovery",
]
VERDICTS = [
    "main pursue", "exploratory pursue", "strong backup", "wildcard",
    "de-risk first", "collaboration-dependent", "watch", "reject",
]
STATUSES = ["Read", *VERDICTS]
ARCHIVE_SCHEMA = {
    "Title": "title", "Venue": "select", "Year": "select", "PDF URL": "url",
    "Classification": "select", "Topic": "relation", "Summary": "rich_text",
    "Score": "number", "Status": "status",
}
TOPICS_SCHEMA = {"Name": "title", "Scope": "rich_text", "Aliases": "rich_text", "Source": "url"}
PLACEHOLDER_BODY = (
    "Placeholder paper: this page was created to archive an idea; "
    "the paper has not been explained with Paper Explainer."
)
RICH_TEXT_LIMIT = 2000
FIGURE_MARK = "Figure placeholder {n}:"


class ArchiveError(Exception):
    """A failure the agent can act on; the message says what to do."""


# ---------------------------------------------------------------- configuration


def config_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    if os.environ.get("PAPER_ARCHIVER_CONFIG"):
        return Path(os.environ["PAPER_ARCHIVER_CONFIG"]).expanduser()
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "paper-reading" / "notion.json"


def load_config(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ArchiveError(f"{path} is not valid JSON: {error}") from error


def save_config(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.chmod(path, 0o600)


def token_from(config: dict, path: Path) -> str:
    """The token comes only from the configuration file, so each file reaches one workspace."""
    token = config.get("token")
    if not token:
        raise ArchiveError(
            f"No Notion token: put {{\"token\": \"...\"}} in {path} (mode 600); "
            "see the archiver's setup guide."
        )
    return token


def destinations() -> dict:
    return json.loads((REFERENCES / "destinations.json").read_text(encoding="utf-8"))


def profile_titles(profile: str | None) -> tuple[str, dict]:
    config = destinations()
    name = profile or config["default_profile"]
    if name not in config["profiles"]:
        raise ArchiveError(f"Unknown profile {name!r}; known: {', '.join(config['profiles'])}.")
    return name, config["profiles"][name]


# ---------------------------------------------------------------- Notion client


class Notion:
    """Minimal Notion REST client with retries on rate limits and server errors."""

    def __init__(self, token: str, attempts: int = 4):
        self.token = token
        self.attempts = attempts

    def request(self, method: str, path: str, body: dict | None = None,
                raw: bytes | None = None, content_type: str | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self.token}", "Notion-Version": NOTION_VERSION}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif raw is not None:
            data = raw
            headers["Content-Type"] = content_type or "application/octet-stream"
        for attempt in range(self.attempts):
            request = urllib.request.Request(NOTION_API + path, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    payload = response.read()
                    return json.loads(payload) if payload else {}
            except urllib.error.HTTPError as error:
                payload = error.read()
                try:
                    detail = json.loads(payload)
                except json.JSONDecodeError:
                    detail = {"message": payload.decode("utf-8", "replace")[:500]}
                if error.code in (429, 500, 502, 503, 504) and attempt + 1 < self.attempts:
                    time.sleep(float(error.headers.get("Retry-After") or 2 ** attempt))
                    continue
                raise ArchiveError(
                    f"Notion {method} {path} failed with {error.code} "
                    f"{detail.get('code', '')}: {detail.get('message', '')}".strip()
                ) from None
            except urllib.error.URLError as error:
                if attempt + 1 < self.attempts:
                    time.sleep(2 ** attempt)
                    continue
                raise ArchiveError(f"Cannot reach Notion ({error.reason}); check the network.") from None
        raise ArchiveError(f"Notion {method} {path} kept failing.")

    def paginate(self, method: str, path: str, body: dict | None = None) -> list[dict]:
        results, cursor = [], None
        while True:
            if method == "GET":
                sep = "&" if "?" in path else "?"
                page = self.request("GET", path + sep + "page_size=100" + (f"&start_cursor={cursor}" if cursor else ""))
            else:
                page = self.request(method, path, {**(body or {}), "page_size": 100,
                                                   **({"start_cursor": cursor} if cursor else {})})
            results.extend(page.get("results", []))
            if not page.get("has_more"):
                return results
            cursor = page.get("next_cursor")

    def upload(self, filename: str, content: bytes, content_type: str) -> str:
        created = self.request("POST", "/file_uploads", {"filename": filename, "content_type": content_type})
        boundary = uuid.uuid4().hex
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
        self.request("POST", f"/file_uploads/{created['id']}/send", raw=body,
                     content_type=f"multipart/form-data; boundary={boundary}")
        return created["id"]


def plain(rich_text: list[dict]) -> str:
    return "".join(part.get("plain_text", "") for part in rich_text or [])


def notion_id(value: str) -> str:
    """Return the dashed UUID in an ID or a Notion URL."""
    match = re.search(r"([0-9a-f]{32})(?:[?#].*)?$", value.replace("-", ""))
    if not match:
        raise ArchiveError(f"{value!r} holds no Notion ID.")
    raw = match.group(1)
    return f"{raw[:8]}-{raw[8:12]}-{raw[12:16]}-{raw[16:20]}-{raw[20:]}"


# ---------------------------------------------------------------- markdown normalization

FENCE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE = re.compile(r"(`+)(.+?)\1")
INLINE_MATH = re.compile(r"(?<![\\$])\$(?!\$)(.+?)(?<![\\$])\$(?!\$)")
PAREN_MATH = re.compile(r"\\\((.+?)\\\)")
MIDLINE_DISPLAY = re.compile(r"(?<!\$)\$\$(?!\$)(.+?)(?<!\$)\$\$(?!\$)")


def split_code_spans(line: str) -> list[tuple[bool, str]]:
    """Split a line into (is_code, text) parts so math rules skip inline code."""
    parts, last = [], 0
    for match in INLINE_CODE.finditer(line):
        parts.append((False, line[last:match.start()]))
        parts.append((True, match.group(0)))
        last = match.end()
    parts.append((False, line[last:]))
    return parts


def normalize_inline(line: str) -> str:
    """Write inline math as $x$: convert \\(x\\) and mid-line $$x$$, trim spaces inside $ x $."""
    out = []
    for is_code, text in split_code_spans(line):
        if not is_code:
            text = PAREN_MATH.sub(lambda m: f"${m.group(1).strip()}$", text)
            text = MIDLINE_DISPLAY.sub(lambda m: f"${m.group(1).strip()}$", text)
            text = INLINE_MATH.sub(lambda m: f"${m.group(1).strip()}$", text)
        out.append(text)
    return "".join(out)


def normalize_markdown(text: str) -> tuple[str, int, list[str]]:
    """Return markdown Notion parses as intended, the display-equation count and warnings.

    Display math becomes a block whose `$$` delimiters sit on their own lines, the only
    form Notion turns into an equation block; formula bodies are never changed.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    warnings: list[str] = []
    in_fence = False
    in_display: str | None = None  # the closing delimiter while inside display math
    equations = 0
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if in_display is None and FENCE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        if in_display is not None:
            if stripped == in_display:
                out.append("$$")
                in_display = None
            elif stripped.endswith(in_display):
                out.extend([line.rstrip()[: -len(in_display)].rstrip(), "$$"])
                in_display = None
            else:
                out.append(line)
            continue
        opener = "$$" if stripped.startswith("$$") else "\\[" if stripped.startswith("\\[") else None
        if opener:
            closer = "$$" if opener == "$$" else "\\]"
            body = stripped[len(opener):]
            equations += 1
            out.append("$$")
            if body.endswith(closer) and body.strip() != "":
                out.extend([body[: -len(closer)].strip(), "$$"])
            elif body == "":
                in_display = closer
            else:
                out.append(body)
                in_display = closer
            continue
        line = normalize_inline(line)
        prose = INLINE_MATH.sub("", "".join(t for c, t in split_code_spans(line) if not c))
        if prose.count("$") % 2:
            warnings.append(f"line {number}: unbalanced $ outside math; check the inline formulas")
        if re.search(r"\\[\\!-/:-@\[-`{-~]", prose):
            warnings.append(f"line {number}: a backslash escape in prose loses its backslash in Notion")
        if re.search(r"</?[A-Za-z][^>]*>", prose):
            warnings.append(f"line {number}: raw HTML is saved as literal text in Notion")
        out.append(line)
    if in_display is not None:
        raise ArchiveError("A display formula is not closed; close it with $$ on its own line.")
    if in_fence:
        raise ArchiveError("A fenced code block is not closed.")
    return "\n".join(out), equations, warnings


# ---------------------------------------------------------------- figures

ORCA_VISUAL = re.compile(r"^::orca-visual\{(.*)\}\s*$")
ATTRIBUTE = re.compile(r'(\w+)="([^"]*)"')
SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+\.html?$")


def replace_css_vars(svg: str) -> str:
    """Resolve var(--name, fallback) to its fallback: an SVG shown as an image has no theme."""
    out, index = [], 0
    while True:
        start = svg.find("var(--", index)
        if start < 0:
            out.append(svg[index:])
            return "".join(out)
        depth, end = 0, start + 3
        while end < len(svg):
            depth += svg[end] == "("
            depth -= svg[end] == ")"
            if depth == 0:
                break
            end += 1
        inner = svg[start + 4:end]
        comma = inner.find(",")
        out.append(svg[index:start])
        out.append(inner[comma + 1:].strip() if comma >= 0 else svg[start:end + 1])
        index = end + 1


def prepare_svg(svg: str) -> str:
    """Make a chat SVG a standalone image: namespace, intrinsic size, static colors, light background."""
    svg = replace_css_vars(svg)
    root_end = svg.index(">")
    root, rest = svg[:root_end], svg[root_end:]
    if "xmlns=" not in root:
        root = root.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    view_box = re.search(r'viewBox="\s*[-\d.]+[\s,]+[-\d.]+[\s,]+([\d.]+)[\s,]+([\d.]+)\s*"', root)
    width = re.search(r'\swidth="([^"]*)"', root)
    if view_box and (not width or width.group(1).endswith("%")):
        root = re.sub(r'\s(width|height)="[^"]*"', "", root)
        root += f' width="{view_box.group(1)}" height="{view_box.group(2)}"'
    style = re.search(r'\sstyle="([^"]*)"', root)
    if style:
        root = root.replace(style.group(0), f' style="background:#ffffff;{style.group(1)}"', 1)
    else:
        root += ' style="background:#ffffff"'
    return root + rest


def extract_figures(text: str, visual_dirs: list[Path]) -> tuple[str, list[dict], list[str], int]:
    """Swap each drawn SVG for a numbered placeholder paragraph.

    Returns the markdown, the figures, warnings and the count of linked images kept as is.
    """
    lines = text.split("\n")
    out: list[str] = []
    figures: list[dict] = []
    warnings: list[str] = []
    linked = 0
    in_fence = False
    index = 0

    def take_caption(position: int, fallback: str) -> tuple[str, int]:
        probe = position
        while probe < len(lines) and not lines[probe].strip():
            probe += 1
        if probe < len(lines) and lines[probe].strip().startswith("Figure:"):
            return lines[probe].strip()[len("Figure:"):].strip(), probe + 1
        return fallback, position

    while index < len(lines):
        line = lines[index]
        if FENCE.match(line):
            in_fence = not in_fence
        if in_fence:
            out.append(line)
            index += 1
            continue
        visual = ORCA_VISUAL.match(line.strip())
        svg_start = line.strip().startswith("<svg")
        if visual or svg_start:
            svg, title = None, ""
            if visual:
                attributes = dict(ATTRIBUTE.findall(visual.group(1)))
                name, title = attributes.get("file", ""), attributes.get("title", "")
                if not SAFE_NAME.match(name):
                    warnings.append(f"orca-visual file {name!r} is not a plain .html name; figure skipped")
                else:
                    source = next((d / name for d in visual_dirs if (d / name).is_file()), None)
                    if source is None:
                        warnings.append(f"orca-visual file {name} not found; its caption stays as text")
                    else:
                        found = re.search(r"<svg\b.*?</svg>", source.read_text(encoding="utf-8"), re.S)
                        svg = found.group(0) if found else None
                        if svg is None:
                            warnings.append(f"{name} holds no <svg>; its caption stays as text")
                index += 1
            else:
                block = []
                while index < len(lines):
                    block.append(lines[index])
                    index += 1
                    if "</svg>" in block[-1]:
                        break
                svg = "\n".join(block).strip()
            caption, after = take_caption(index, title)
            if svg is None:
                if caption:
                    out.append(f"Figure: {caption}")
                index = after
                continue
            number = len(figures) + 1
            figures.append({"number": number, "caption": caption, "svg": prepare_svg(svg),
                            "placeholder": FIGURE_MARK.format(n=number)})
            out.append(f"{FIGURE_MARK.format(n=number)} {caption}".rstrip())
            index = after
            continue
        if re.match(r"^\s*!\[[^\]]*\]\(https?://[^)]+\)\s*$", line):
            linked += 1
        out.append(line)
        index += 1
    return "\n".join(out), figures, warnings, linked


# ---------------------------------------------------------------- explanation parsing

HEADER = [
    re.compile(r"^\*\*Paper:\*\* (?P<paper>.+)$"),
    re.compile(r"^\*\*Authors:\*\* (?P<authors>.+)$"),
    re.compile(r"^\*\*Version:\*\* (?P<version>.+)$"),
    re.compile(r"^\*\*Type:\*\* (?P<classification>.+?) \((?P<profile>ml|ai4bio)\) · \*\*Topic:\*\* (?P<topic>.+)$"),
]
SCORE_LINE = re.compile(r"^\*\*Score:\*\* ([1-5])/5\b", re.M)
NOTE_SCORE = re.compile(r"^- \*\*Score:\*\* .*?([1-5])(?:/5)?\s*(?:—|-|$)", re.M)


def level_two_headings(text: str) -> list[str]:
    headings, fenced = [], False
    for line in text.split("\n"):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced and line.startswith("## "):
            headings.append(line[3:].strip())
    return headings


def section_text(text: str, heading: str) -> str:
    match = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    return match.group(1).strip() if match else ""


def parse_paper_line(value: str) -> dict:
    parts = value.rsplit(" · ", 2)
    if len(parts) != 3:
        raise ArchiveError("The **Paper:** line must read '<title> · <venue> <year> · <full-text url>'.")
    title, venue_year, url = (part.strip() for part in parts)
    match = re.match(r"^(.*?)\s*(\d{4}|Unknown)$", venue_year)
    venue, year = (match.group(1).strip(), match.group(2)) if match else (venue_year, "Unknown")
    return {
        "Title": title,
        "Venue": None if venue in ("", "Unknown") else venue,
        "Year": None if year == "Unknown" else year,
        "PDF URL": url if re.match(r"^https?://", url) else None,
    }


def parse_explanation(text: str) -> tuple[dict, str | None, list[str]]:
    """Return the page properties, the topic value and blocking errors."""
    errors: list[str] = []
    lines = [line for line in text.strip().split("\n")]
    properties: dict = {}
    topic = None
    for position, pattern in enumerate(HEADER):
        match = pattern.match(lines[position].strip()) if position < len(lines) else None
        if not match:
            label = ["**Paper:**", "**Authors:**", "**Version:**", "**Type:** … · **Topic:**"][position]
            errors.append(f"header line {position + 1} must be the {label} line of the explanation contract")
            continue
        if position == 0:
            try:
                properties.update(parse_paper_line(match.group("paper")))
            except ArchiveError as error:
                errors.append(str(error))
        if position == 3:
            classification = match.group("classification").strip()
            if classification not in CLASSIFICATIONS:
                errors.append(f"classification {classification!r} is not one of the nine contribution types")
            properties["Classification"] = classification
            topic = match.group("topic").strip()
            topic = None if topic == "Unknown" else topic
    headings = level_two_headings(text)
    paper_headings = [h for h in headings if h != NOTES_HEADING]
    if paper_headings != SECTIONS:
        errors.append(f"the ## headings must be exactly {SECTIONS} in order, then optionally "
                      f"'## {NOTES_HEADING}'; found {headings}")
    if NOTES_HEADING in headings and headings[-1] != NOTES_HEADING:
        errors.append(f"'## {NOTES_HEADING}' must come last")
    scores = SCORE_LINE.findall(section_text(text, "Assessment"))
    if len(scores) != 1:
        errors.append("## Assessment needs exactly one '**Score:** <1-5>/5 — <reason>' line")
    score = int(scores[0]) if scores else None
    note_scores = NOTE_SCORE.findall(section_text(text, NOTES_HEADING))
    if note_scores:
        score = int(note_scores[-1])
    properties["Score"] = score
    properties["Summary"] = section_text(text, "Takeaway")
    properties["Status"] = "Read"
    return properties, topic, errors


def header_values(text: str) -> dict:
    """Authors, version and profile from the header, which the Markdown note records."""
    lines = text.strip().split("\n")
    values = {}
    for position, key in ((1, "authors"), (2, "version"), (3, "profile")):
        match = HEADER[position].match(lines[position].strip()) if position < len(lines) else None
        if match:
            values[key] = match.group(key).strip()
    return values


def count_notes(text: str) -> int:
    notes = section_text(text, NOTES_HEADING)
    return len(re.findall(rf"^- \*\*(?:{'|'.join(NOTE_LABELS)}):\*\*", notes, re.M))


def parse_card(text: str) -> tuple[dict, list[str]]:
    """Read an idea card written as '### <Field>' sections; return the idea page and errors."""
    fields: list[tuple[str, str]] = []
    for match in re.finditer(r"^### (.+?)\n(.*?)(?=^### |\Z)", text.strip() + "\n", re.S | re.M):
        fields.append((match.group(1).strip(), match.group(2).strip()))
    names = [name for name, _ in fields]
    errors = [f"the card has no '### {name}' field" for name in ("Title", "Verdict") if name not in names]
    if errors:
        return {}, errors
    values = dict(fields)
    verdict_text = values["Verdict"].lower()
    found = sorted((verdict_text.find(v), v) for v in VERDICTS if v in verdict_text)
    if not found:
        return {}, [f"the card's Verdict names none of {VERDICTS}"]
    body = "\n\n".join(f"### {name}\n\n{content}" for name, content in fields if name not in ("Title", "Changes"))
    return {"title": values["Title"], "verdict": found[0][1], "markdown": body}, []


def rich_text(value: str) -> list[dict]:
    """Rich text for a property: inline $math$ as equations, **bold** kept, 2,000-character pieces."""
    pieces: list[dict] = []
    for part in re.split(r"(\$[^$\n]+\$)", value):
        if not part:
            continue
        if part.startswith("$") and part.endswith("$") and len(part) > 2:
            pieces.append({"type": "equation", "equation": {"expression": part[1:-1]}})
            continue
        for chunk in re.split(r"(\*\*[^*]+\*\*)", part):
            if not chunk:
                continue
            bold = chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4
            content = chunk[2:-2] if bold else chunk
            for start in range(0, len(content), RICH_TEXT_LIMIT):
                piece = {"type": "text", "text": {"content": content[start:start + RICH_TEXT_LIMIT]}}
                if bold:
                    piece["annotations"] = {"bold": True}
                pieces.append(piece)
    return pieces[:100]


# ---------------------------------------------------------------- markdown note

NOTE_FIELDS = [
    "title", "authors", "venue", "year", "pdf_url", "version", "classification", "profile",
    "topic", "score", "status", "idea", "summary", "archived",
]


def note_stem(title: str) -> str:
    """The note's file name: the title's lowercase ASCII words joined by hyphens."""
    stem = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")[:80].strip("-")
    return stem or "paper-" + hashlib.sha256(title.encode("utf-8")).hexdigest()[:8]


def yaml_value(value: object) -> str:
    """A YAML scalar: numbers and dates as they are, strings double-quoted (JSON escapes are YAML escapes)."""
    if isinstance(value, (int, datetime.date)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def note_text(plan: dict, topic: str | None, archived: datetime.date) -> tuple[str, dict[str, str]]:
    """Return the note and its figure files: frontmatter, the archive file as written, the idea card."""
    props, header, note = plan["properties"], plan.get("header", {}), plan["note"]
    year = props.get("Year")
    values = {
        "title": props["Title"], "authors": header.get("authors"), "venue": props.get("Venue"),
        "year": int(year) if year and str(year).isdigit() else year, "pdf_url": props.get("PDF URL"),
        "version": header.get("version"), "classification": props.get("Classification"),
        "profile": header.get("profile"), "topic": topic, "score": props.get("Score"),
        "status": props["Status"], "idea": plan["idea"]["title"] if plan["idea"] else None,
        "summary": props.get("Summary") or None, "archived": archived,
    }
    front = "\n".join(f"{key}: {yaml_value(values[key])}" for key in NOTE_FIELDS if values[key] is not None)
    files, links = {}, {}
    for figure in plan["figures"]:
        name = f"{note['stem']}-figure-{figure['number']}.svg"
        files[name] = figure["svg"]
        caption = f"\nFigure: {figure['caption']}" if figure["caption"] else ""
        links[f"{figure['placeholder']} {figure['caption']}".rstrip()] = f"![Figure {figure['number']}]({name}){caption}"
    body = "\n".join(links.get(line, line) for line in note["body"].split("\n"))
    if plan["idea"]:
        body += "\n\n## Idea card\n\n" + note["idea"]
    return f"---\n{front}\n---\n\n{body.strip()}\n", files


def write_note(plan: dict, topic: str | None, plan_path: Path) -> str:
    """Write the note and its figure files; a rerun after success writes nothing."""
    state = plan["state"]
    if state.get("note"):
        return state["note"]
    note = plan["note"]
    folder, path = Path(note["folder"]), Path(note["path"])
    folder.mkdir(parents=True, exist_ok=True)
    text, files = note_text(plan, topic, datetime.date.today())
    for old in folder.glob(f"{note['stem']}-figure-*.svg"):
        old.unlink()
    for name, svg in files.items():
        (folder / name).write_text(svg, encoding="utf-8")
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=folder, prefix=f".{note['stem']}.",
                                         suffix=".tmp", delete=False)
    try:
        with handle:
            handle.write(text)
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise
    state["note"] = str(path)
    save(plan, plan_path)
    return str(path)


# ---------------------------------------------------------------- setup


def resolve_data_source(client: Notion, reference: str | None, title: str) -> dict:
    if reference:
        identifier = notion_id(reference)
        try:
            return client.request("GET", f"/data_sources/{identifier}")
        except ArchiveError:
            database = client.request("GET", f"/databases/{identifier}")
            sources = database.get("data_sources", [])
            if len(sources) != 1:
                raise ArchiveError(f"Database {reference} has {len(sources)} data sources; give the data source link.")
            return client.request("GET", f"/data_sources/{sources[0]['id']}")
    found = client.paginate("POST", "/search", {"query": title, "filter": {"property": "object", "value": "data_source"}})
    exact = [item for item in found if plain(item.get("title", [])) == title]
    if len(exact) != 1:
        listing = "; ".join(f"{plain(i.get('title', []))} {i.get('url', '')}" for i in exact) or "none"
        raise ArchiveError(
            f"Found {len(exact)} databases titled {title!r} that the integration can see ({listing}). "
            "Share exactly one with the integration, or pass its link."
        )
    return client.request("GET", f"/data_sources/{exact[0]['id']}")


def schema_problems(source: dict, expected: dict, label: str) -> list[str]:
    properties = source.get("properties", {})
    problems = []
    for name, kind in expected.items():
        actual = properties.get(name, {}).get("type")
        if actual != kind:
            problems.append(f"{label}: property {name!r} must be {kind}" + (f", found {actual}" if actual else ", missing"))
    return problems


def options(source: dict, name: str) -> list[str]:
    prop = source.get("properties", {}).get(name, {})
    return [option["name"] for option in prop.get(prop.get("type", ""), {}).get("options", [])]


def command_setup(args: argparse.Namespace) -> dict:
    path = config_path(args.config)
    config = load_config(path)
    client = Notion(token_from(config, path))
    bot = client.request("GET", "/users/me")
    profile, titles = profile_titles(args.profile)
    archive = resolve_data_source(client, args.archive, titles["database_title"])
    topics = resolve_data_source(client, args.topics, titles["topics_database_title"])
    problems = schema_problems(archive, ARCHIVE_SCHEMA, "archive") + schema_problems(topics, TOPICS_SCHEMA, "topics")
    relation = archive.get("properties", {}).get("Topic", {}).get("relation", {})
    if relation and relation.get("data_source_id") != topics["id"]:
        problems.append("archive: Topic must relate to the topics database")
    missing = [o for o in CLASSIFICATIONS if o not in options(archive, "Classification")]
    if missing:
        problems.append(f"archive: add Classification options {missing}")
    missing = [o for o in STATUSES if o not in options(archive, "Status")]
    if missing:
        problems.append(f"archive: add Status options {missing}")
    if not problems:
        config.setdefault("profiles", {})[profile] = {
            "archive_data_source_id": archive["id"], "archive_url": archive.get("url", ""),
            "topics_data_source_id": topics["id"], "topics_url": topics.get("url", ""),
        }
        save_config(path, config)
    return {
        "ok": not problems, "integration": bot.get("name"), "profile": profile, "config": str(path),
        "archive": {"id": archive["id"], "title": plain(archive.get("title", [])), "url": archive.get("url")},
        "topics": {"id": topics["id"], "title": plain(topics.get("title", [])), "url": topics.get("url")},
        "problems": problems,
    }


# ---------------------------------------------------------------- plan


def pinned(config: dict, profile: str) -> dict:
    entry = config.get("profiles", {}).get(profile)
    if not entry:
        raise ArchiveError(f"Profile {profile!r} is not set up; run the setup command first.")
    return entry


def topic_entries(client: Notion, topics_id: str) -> list[dict]:
    entries = []
    for page in client.paginate("POST", f"/data_sources/{topics_id}/query", {}):
        props = page.get("properties", {})
        entries.append({
            "id": page["id"],
            "name": plain(props.get("Name", {}).get("title", [])),
            "aliases": plain(props.get("Aliases", {}).get("rich_text", [])),
            "scope": plain(props.get("Scope", {}).get("rich_text", [])),
        })
    return entries


def exact_topic(entries: list[dict], value: str | None) -> dict | None:
    if not value:
        return None
    wanted = value.casefold()
    for entry in entries:
        names = [entry["name"], *re.split(r"[,;]", entry["aliases"])]
        if any(name.strip().casefold() == wanted for name in names if name.strip()):
            return entry
    return None


def earlier_archives(client: Notion, archive_id: str, title: str, pdf_url: str | None) -> list[dict]:
    query = {"filter": {"property": "Title", "title": {"equals": title}}}
    matches = []
    for page in client.paginate("POST", f"/data_sources/{archive_id}/query", query):
        url = page.get("properties", {}).get("PDF URL", {}).get("url")
        if pdf_url and url and url != pdf_url:
            continue
        matches.append({"id": page["id"], "url": page.get("url"), "title": title})
    return matches


def build_plan(text: str | None, card_text: str | None, visual_dirs: list[Path],
               placeholder: dict | None = None) -> dict:
    """Validate and convert the archive file and card; pure, no network."""
    errors: list[str] = []
    warnings: list[str] = []
    idea = None
    note_idea = ""
    if card_text is not None:
        idea, card_errors = parse_card(card_text)
        errors += card_errors
        if idea:
            note_idea = f"### Title\n\n{idea['title']}\n\n{idea['markdown']}"
            idea["markdown"], _, card_warnings = normalize_markdown(idea["markdown"])
            warnings += [f"card {w}" for w in card_warnings]
    header: dict = {}
    if placeholder is not None:
        if idea is None:
            errors.append("a placeholder page needs an idea card")
        properties = {
            "Title": placeholder["title"], "Venue": placeholder.get("venue"), "Year": placeholder.get("year"),
            "PDF URL": placeholder.get("pdf_url"), "Classification": None, "Summary": "",
            "Score": None, "Status": "Read",
        }
        body, figures, equations, linked, topic, notes = PLACEHOLDER_BODY, [], 0, 0, None, 0
        note_body = PLACEHOLDER_BODY
        headings: list[str] = []
    else:
        properties, topic, parse_errors = parse_explanation(text or "")
        errors += parse_errors
        header = header_values(text or "")
        body, figures, figure_warnings, linked = extract_figures(text.strip(), visual_dirs)
        note_body = body
        warnings += figure_warnings
        try:
            body, equations, body_warnings = normalize_markdown(body)
            warnings += body_warnings
        except ArchiveError as error:
            errors.append(str(error))
            equations = 0
        headings = level_two_headings(body)
        notes = count_notes(text)
    if idea:
        properties["Status"] = idea["verdict"]
    return {
        "format": 1,
        "mode": "placeholder" if placeholder is not None else "paper",
        "properties": properties,
        "header": header,
        "topic_value": topic,
        "markdown": body,
        "note": {"body": note_body, "idea": note_idea},
        "figures": figures,
        "idea": idea,
        "notes": notes,
        "expect": {"headings": headings, "display_equations": equations,
                   "images": len(figures) + linked, "idea_page": idea is not None},
        "errors": errors,
        "warnings": warnings,
        "state": {},
    }


def visual_dirs_from(args: argparse.Namespace, source: Path | None) -> list[Path]:
    dirs = [Path(d).expanduser() for d in (args.visuals or [])]
    if os.environ.get("ORCA_CHAT_SCRATCH_DIR"):
        dirs.append(Path(os.environ["ORCA_CHAT_SCRATCH_DIR"]))
    if source is not None:
        dirs.append(source.parent)
    return dirs


def command_plan(args: argparse.Namespace) -> dict:
    path = config_path(args.config)
    profile, _ = profile_titles(args.profile)
    if args.no_notion and not args.markdown:
        raise ArchiveError("Nothing to archive to: --no-notion needs --markdown <folder>.")
    source = Path(args.file).expanduser() if args.file else None
    card = Path(args.card).expanduser().read_text(encoding="utf-8") if args.card else None
    placeholder = None
    if args.placeholder_title:
        placeholder = {"title": args.placeholder_title, "venue": args.venue, "year": args.year, "pdf_url": args.pdf_url}
    elif source is None:
        raise ArchiveError("Give the archive file, or --placeholder-title with --card.")
    text = source.read_text(encoding="utf-8") if source else None
    plan = build_plan(text, card, visual_dirs_from(args, source), placeholder)
    plan["profile"] = profile
    plan["notion"] = not args.no_notion
    title = plan["properties"].get("Title")
    if args.markdown and title:
        folder = Path(args.markdown).expanduser().resolve()
        stem = note_stem(title)
        note_path = folder / f"{stem}.md"
        plan["note"].update({"folder": str(folder), "stem": stem, "path": str(note_path), "exists": note_path.exists()})
    else:
        plan["note"] = None
    if not plan["errors"] and plan["notion"]:
        config = load_config(path)
        ids = pinned(config, profile)
        plan["archive_data_source_id"] = ids["archive_data_source_id"]
        plan["topics_data_source_id"] = ids["topics_data_source_id"]
        client = Notion(token_from(config, path))
        props = plan["properties"]
        plan["duplicates"] = earlier_archives(client, ids["archive_data_source_id"], props["Title"], props["PDF URL"])
        entries = topic_entries(client, ids["topics_data_source_id"])
        match = exact_topic(entries, plan["topic_value"])
        plan["topic_match"] = match
        plan["topic_candidates"] = [] if match or not plan["topic_value"] else entries
    out = Path(args.out).expanduser() if args.out else (
        source.with_suffix(".plan.json") if source else Path.cwd() / "placeholder.plan.json")
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    props = plan["properties"]
    return {
        "ok": not plan["errors"], "plan": str(out), "mode": plan["mode"],
        "properties": {k: (v if k != "Summary" else f"{len(v)} characters") for k, v in props.items()},
        "notion": plan["notion"],
        "note": plan["note"]["path"] if plan["note"] else None,
        "note_exists": bool(plan["note"] and plan["note"]["exists"]),
        "topic_value": plan["topic_value"],
        "topic_match": plan.get("topic_match"),
        "topic_candidates": plan.get("topic_candidates", []),
        "duplicates": plan.get("duplicates", []),
        "figures": len(plan["figures"]), "display_equations": plan["expect"]["display_equations"],
        "notes": plan["notes"], "idea_page": plan["idea"]["title"] if plan["idea"] else None,
        "errors": plan["errors"], "warnings": plan["warnings"],
    }


# ---------------------------------------------------------------- commit


def page_properties(plan: dict, topic_id: str | None) -> dict:
    props = plan["properties"]
    out: dict = {"Title": {"title": rich_text(props["Title"])}, "Status": {"status": {"name": props["Status"]}}}
    out["Venue"] = {"select": {"name": props["Venue"]} if props.get("Venue") else None}
    out["Year"] = {"select": {"name": props["Year"]} if props.get("Year") else None}
    out["PDF URL"] = {"url": props.get("PDF URL")}
    if plan["mode"] == "paper":
        out["Classification"] = {"select": {"name": props["Classification"]}}
        out["Summary"] = {"rich_text": rich_text(props["Summary"])}
        out["Score"] = {"number": props["Score"]}
        out["Topic"] = {"relation": [{"id": topic_id}] if topic_id else []}
    return out


def save(plan: dict, path: Path) -> None:
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")


def create_topic(client: Notion, plan: dict, name: str, args: argparse.Namespace) -> str:
    if not args.scope:
        raise ArchiveError(f"Creating the topics entry {name!r} needs --scope, and the user's confirmation of the topic.")
    props = {"Name": {"title": rich_text(name)}, "Scope": {"rich_text": rich_text(args.scope)}}
    if args.aliases:
        props["Aliases"] = {"rich_text": rich_text(args.aliases)}
    if args.source:
        props["Source"] = {"url": args.source}
    page = client.request("POST", "/pages", {
        "parent": {"type": "data_source_id", "data_source_id": plan["topics_data_source_id"]},
        "properties": props})
    return page["id"]


def choose_topic(client: Notion, plan: dict, args: argparse.Namespace, plan_path: Path) -> str | None:
    state = plan["state"]
    if plan["mode"] != "paper" or args.no_topic:
        return None
    if state.get("topic_id"):
        return state["topic_id"]
    if args.new_topic:
        topic_id = create_topic(client, plan, args.new_topic, args)
    elif args.topic_name:
        # A topic chosen from a pool kept outside Notion: link its entry, or create one under its name.
        match = exact_topic(topic_entries(client, plan["topics_data_source_id"]), args.topic_name)
        topic_id = match["id"] if match else create_topic(client, plan, args.topic_name, args)
    elif args.topic_id:
        topic_id = notion_id(args.topic_id)
    elif plan.get("topic_match"):
        topic_id = plan["topic_match"]["id"]
    elif not plan.get("topic_value"):
        return None
    else:
        raise ArchiveError(f"Topic {plan['topic_value']!r} matches no entry exactly: pass --topic-id for an "
                           "existing entry, --new-topic with --scope after the user confirms it, or --topic-name.")
    if args.add_alias and plan.get("topic_value"):
        entry = client.request("GET", f"/pages/{topic_id}")
        aliases = plain(entry.get("properties", {}).get("Aliases", {}).get("rich_text", []))
        if plan["topic_value"].casefold() not in [a.strip().casefold() for a in re.split(r"[,;]", aliases)]:
            joined = f"{aliases}, {plan['topic_value']}" if aliases.strip() else plan["topic_value"]
            client.request("PATCH", f"/pages/{topic_id}", {"properties": {"Aliases": {"rich_text": rich_text(joined)}}})
    state["topic_id"] = topic_id
    save(plan, plan_path)
    return topic_id


def child_pages(client: Notion, page_id: str) -> list[dict]:
    return [block for block in client.paginate("GET", f"/blocks/{page_id}/children") if block["type"] == "child_page"]


def write_page(client: Notion, plan: dict, args: argparse.Namespace, topic_id: str | None, plan_path: Path) -> str:
    state = plan["state"]
    if state.get("page_id"):
        return state["page_id"]
    properties = page_properties(plan, topic_id)
    if args.update:
        page_id = notion_id(args.update)
        keep = ""
        if not plan["idea"]:
            tags = []
            for block in child_pages(client, page_id):
                page = client.request("GET", f"/pages/{block['id']}")
                tags.append(f'<page url="{page["url"]}">{block["child_page"]["title"]}</page>')
            keep = "\n\n" + "\n\n".join(tags) if tags else ""
            if tags:
                # The kept idea page still carries the verdict, so Status keeps its value.
                properties.pop("Status")
                current = client.request("GET", f"/pages/{page_id}")
                plan["properties"]["Status"] = (current["properties"]["Status"].get("status") or {}).get("name")
        client.request("PATCH", f"/pages/{page_id}", {"properties": properties})
        client.request("PATCH", f"/pages/{page_id}/markdown", {
            "type": "replace_content",
            "replace_content": {"new_str": plan["markdown"] + keep, "allow_deleting_content": bool(plan["idea"])},
            "markdown_version": "v2",
        })
    else:
        page = client.request("POST", "/pages", {
            "parent": {"type": "data_source_id", "data_source_id": plan["archive_data_source_id"]},
            "properties": properties, "markdown": plan["markdown"], "markdown_version": "v2"})
        page_id = page["id"]
    state["page_id"] = page_id
    save(plan, plan_path)
    return page_id


def place_figures(client: Notion, plan: dict, page_id: str, plan_path: Path) -> list[str]:
    """Insert each figure after its placeholder paragraph, then delete the placeholder.

    Each step is recorded, so a rerun neither inserts an image twice nor leaves a placeholder.
    """
    state = plan["state"]
    progress = state.setdefault("figures", {})
    pending = [f for f in plan["figures"] if progress.get(str(f["number"])) != "done"]
    if not pending:
        return []
    problems = []
    blocks = client.paginate("GET", f"/blocks/{page_id}/children")
    for figure in pending:
        key = str(figure["number"])
        holder = next((b for b in blocks if b["type"] == "paragraph"
                       and plain(b["paragraph"]["rich_text"]).startswith(figure["placeholder"])), None)
        if holder is None:
            problems.append(f"figure {figure['number']}: placeholder paragraph not found")
            continue
        if progress.get(key) != "inserted":
            upload_id = client.upload(f"figure-{figure['number']}.svg", figure["svg"].encode("utf-8"), "image/svg+xml")
            image = {"type": "image", "image": {"type": "file_upload", "file_upload": {"id": upload_id},
                                                 "caption": rich_text(figure["caption"])}}
            client.request("PATCH", f"/blocks/{page_id}/children", {
                "children": [image], "position": {"type": "after_block", "after_block": {"id": holder["id"]}}})
            progress[key] = "inserted"
            save(plan, plan_path)
        client.request("DELETE", f"/blocks/{holder['id']}")
        progress[key] = "done"
        save(plan, plan_path)
    return problems


def write_idea(client: Notion, plan: dict, page_id: str, plan_path: Path) -> str | None:
    state = plan["state"]
    if not plan["idea"]:
        return None
    if not state.get("idea_id"):
        idea = client.request("POST", "/pages", {
            "parent": {"type": "page_id", "page_id": page_id},
            "properties": {"title": {"title": rich_text(plan["idea"]["title"])}},
            "markdown": plan["idea"]["markdown"], "markdown_version": "v2"})
        state["idea_id"], state["idea_url"] = idea["id"], idea.get("url")
        save(plan, plan_path)
    return state.get("idea_url")


def verify(client: Notion, plan: dict, page_id: str, topic_id: str | None) -> tuple[dict, list[str]]:
    """Check the written page against the plan without returning its text."""
    problems = []
    page = client.request("GET", f"/pages/{page_id}")
    props = page.get("properties", {})
    expected = plan["properties"]
    if plain(props.get("Title", {}).get("title", [])) != expected["Title"]:
        problems.append("Title differs from the plan")
    if (props.get("Status", {}).get("status") or {}).get("name") != expected["Status"]:
        problems.append("Status differs from the plan")
    if plan["mode"] == "paper":
        if props.get("Score", {}).get("number") != expected["Score"]:
            problems.append("Score differs from the plan")
        related = [r["id"] for r in props.get("Topic", {}).get("relation", [])]
        if related != ([topic_id] if topic_id else []):
            problems.append("Topic relation differs from the plan")
    markdown = client.request("GET", f"/pages/{page_id}/markdown")
    text = markdown.get("markdown", "")
    if markdown.get("truncated") or markdown.get("unknown_block_ids"):
        problems.append("Notion reports the page as truncated or partly unreadable")
    headings = re.findall(r"^## (.+)$", text, re.M)
    if [h.strip() for h in headings] != plan["expect"]["headings"]:
        problems.append(f"headings differ: expected {plan['expect']['headings']}, found {headings}")
    equations = sum(1 for line in text.split("\n") if line.strip() == "$$") // 2
    if equations != plan["expect"]["display_equations"]:
        problems.append(f"{equations} display equations, expected {plan['expect']['display_equations']}")
    blocks = client.paginate("GET", f"/blocks/{page_id}/children")
    images = sum(1 for b in blocks if b["type"] == "image")
    if images != plan["expect"]["images"]:
        problems.append(f"{images} images, expected {plan['expect']['images']}")
    if "Figure placeholder " in text:
        problems.append("a figure placeholder is still on the page")
    ideas = sum(1 for b in blocks if b["type"] == "child_page")
    if plan["expect"]["idea_page"] and ideas < 1:
        problems.append("the idea page is missing")
    return {"url": page.get("url"), "images": images, "display_equations": equations}, problems


def note_topic(client: Notion | None, plan: dict, args: argparse.Namespace, topic_id: str | None) -> str | None:
    """The topic name the note records: the named topic, else the linked entry's Name, else the explanation's value."""
    if plan["mode"] != "paper" or args.no_topic:
        return None
    if args.topic_name or args.new_topic:
        return args.topic_name or args.new_topic
    if client is None:
        return plan.get("topic_value")
    if topic_id is None:
        return None
    match = plan.get("topic_match")
    if match and match["id"] == topic_id:
        return match["name"]
    entry = client.request("GET", f"/pages/{topic_id}")
    return plain(entry.get("properties", {}).get("Name", {}).get("title", [])) or None


def command_commit(args: argparse.Namespace) -> dict:
    plan_path = Path(args.plan).expanduser()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("errors"):
        raise ArchiveError("The plan has errors; fix the archive file and run plan again.")
    notion, note, state = plan.get("notion", True), plan.get("note"), plan["state"]
    note = note if note and note.get("path") else None
    if notion and plan.get("duplicates") and not (args.update or args.new or state.get("page_id")):
        listing = ", ".join(d["url"] for d in plan["duplicates"])
        raise ArchiveError(f"Earlier archives exist ({listing}); ask the user, then pass --update <page> or --new.")
    if note and note["exists"] and not (args.replace_note or state.get("note")):
        raise ArchiveError(f"A note for this paper already exists ({note['path']}); ask the user, then pass --replace-note.")
    client = None
    if notion:
        path = config_path(args.config)
        client = Notion(token_from(load_config(path), path))
    topic_id = choose_topic(client, plan, args, plan_path) if notion else None
    note_path = write_note(plan, note_topic(client, plan, args, topic_id), plan_path) if note else None
    props = plan["properties"]
    report = {
        "ok": True, "url": None, "page_id": None, "updated": bool(args.update), "note": note_path,
        "title": props["Title"], "topic_id": topic_id, "score": props.get("Score"), "status": props["Status"],
        "figures": len(plan["figures"]), "images": None, "display_equations": None, "notes": plan.get("notes", 0),
        "idea_page": None, "warnings": plan.get("warnings", []), "problems": [],
    }
    if not notion:
        return report
    page_id = write_page(client, plan, args, topic_id, plan_path)
    problems = place_figures(client, plan, page_id, plan_path)
    idea_url = write_idea(client, plan, page_id, plan_path)
    result, verify_problems = verify(client, plan, page_id, topic_id)
    problems += verify_problems
    report.update({
        "ok": not problems, "url": result["url"], "page_id": page_id, "status": props["Status"],
        "images": result["images"], "display_equations": result["display_equations"],
        "idea_page": idea_url, "problems": problems,
    })
    return report


# ---------------------------------------------------------------- CLI


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root.add_argument("--config", help="file holding the Notion token and pinned databases "
                                       "(default: $PAPER_ARCHIVER_CONFIG or ~/.config/paper-reading/notion.json)")
    root.add_argument("--profile", help="destination profile from references/destinations.json")
    sub = root.add_subparsers(dest="command", required=True)

    setup = sub.add_parser("setup", help="check the token and pin the archive and topics databases")
    setup.add_argument("--archive", help="archive database or data source link, instead of a title search")
    setup.add_argument("--topics", help="topics database or data source link, instead of a title search")

    plan = sub.add_parser("plan", help="validate the archive file and look up topics and earlier archives")
    plan.add_argument("file", nargs="?", help="explanation markdown, with any '## Discussion notes' last")
    plan.add_argument("--card", help="idea card as '### <Field>' sections")
    plan.add_argument("--visuals", action="append", help="folder holding orca-visual files (repeatable)")
    plan.add_argument("--out", help="plan file (default: <file>.plan.json)")
    plan.add_argument("--placeholder-title", help="file the card under a placeholder page with this verified title")
    plan.add_argument("--venue")
    plan.add_argument("--year")
    plan.add_argument("--pdf-url")
    plan.add_argument("--markdown", help="also write a Markdown note into this folder")
    plan.add_argument("--no-notion", action="store_true", help="write only the Markdown note, without Notion")

    commit = sub.add_parser("commit", help="write the planned note, page, figures and idea page, then verify")
    commit.add_argument("plan", help="plan file from the plan command")
    topic = commit.add_mutually_exclusive_group()
    topic.add_argument("--topic-id", help="existing topics entry to link")
    topic.add_argument("--new-topic", help="name of a confirmed new topics entry")
    topic.add_argument("--topic-name", help="topic chosen from a pool kept outside Notion: link the entry with "
                                            "this Name or alias, or create it with --scope")
    topic.add_argument("--no-topic", action="store_true", help="leave Topic empty")
    commit.add_argument("--scope", help="Scope of a topics entry this command creates")
    commit.add_argument("--aliases", help="Aliases of a topics entry this command creates, comma-separated")
    commit.add_argument("--source", help="Source URL of a topics entry this command creates")
    commit.add_argument("--add-alias", action="store_true", help="add the topic value to the linked entry's Aliases")
    target = commit.add_mutually_exclusive_group()
    target.add_argument("--update", help="earlier archive page to replace, after the user confirms")
    target.add_argument("--new", action="store_true", help="create a new page despite earlier archives")
    commit.add_argument("--replace-note", action="store_true", help="replace an earlier note, after the user confirms")
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    handlers = {"setup": command_setup, "plan": command_plan, "commit": command_commit}
    try:
        result = handlers[args.command](args)
    except ArchiveError as error:
        result = {"ok": False, "error": str(error)}
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
