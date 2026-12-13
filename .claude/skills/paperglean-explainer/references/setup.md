# Paper Server Setup

Read this when the user asks to set up paper lookup, or when no available tool can find or read a paper the task needs.
In Claude Code the skill's plugin provides the server as `paper-server`, and enabling the plugin asks once for your MCP host, the host name of the deployment that serves `https://<your-mcp-host>/paper-server`.
This guide covers other hosts, a standalone skill folder, sign-in and failures.
Supplied papers and primary-source web pages still work without the server, so a setup gap never stops the work: continue and report it.
A task does not authorize changing the host's MCP configuration: prepare the change, then apply it only within the user's request or approval.

## Capabilities

The server documents its own tools; hosts may prefix their names, so match tools by role.

| Role | What the server provides |
| --- | --- |
| Search | Papers by keywords, one source per call: Semantic Scholar, arXiv, OpenReview, OpenAlex and PubMed by default |
| Record | One paper from an identifier (including a PMID or PMCID), URL or exact title, with its OpenReview decision and mean review rating when it is there |
| Expansion | Citing papers, references, and papers similar to one to five examples |
| Full text | A paper's outline, review status, version read (published or preprint) and text by section, with a figure index and rendered figure pages, by route (`ml` or `ai4bio`) |

Review text, author responses and meta-reviews are not served; read them on the web when needed.
Another server, or several that together cover these roles, also works.
A search result, abstract, snippet or open-access link is not full text: read the paper itself before relying on its content.

## Register

The server is reached over HTTPS at `https://<your-mcp-host>/paper-server`, with the host name the user gives.
Register it under the name `paper-server`:

- Claude Code with the plugin enabled: nothing to register; to change the host, edit the plugin's `mcp_host` option in `/config`.
- Claude Code without the plugin: `claude mcp add --transport http --scope user paper-server <url>`, then authenticate through `/mcp`; `--scope project` writes the repository's `.mcp.json` for cloud sessions and shared projects.
- Codex: the plugin's entry keeps the `<your-mcp-host>` placeholder, so register the server yourself under the same name with `codex mcp add paper-server --url <url>`, then complete the sign-in it starts; for a shared project, add it to the repository's `.codex/config.toml`.
- claude.ai, Cowork and the Claude apps: add it as a custom connector and sign in.
- ChatGPT: add it as a custom connector where the workspace allows it.
- A host that reads an `mcpServers` JSON file: merge in the entry from `mcp.json` beside this guide, replacing `<your-mcp-host>`.

The host signs in through the deployment's own access layer; provider credentials stay with the service.
Never write a secret into Markdown, artifacts or a committed file; refer to it by environment variable name.
In a cloud environment with restricted network access, allow the endpoint's host.
Start a new session after registering or changing an endpoint.

## Verify

Inspect the registration without printing secrets (`claude mcp get paper-server` or `codex mcp get paper-server --json`) and check the effective URL: a user-level registration of the same name or URL overrides the plugin's.
Look up a known paper by title, read its outline and the start of its main text, then one of its figure pages.
Then read a journal article on the `ai4bio` route; a summary without `route` means the deployment predates routes and needs updating.
Report registration, sign-in, tool discovery and each read separately; a sign-in page or HTTP 401 is a setup gap, not a missing paper.
