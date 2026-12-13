# paper-server

An MCP server for finding and reading research papers, exported from PaperGlean.
It serves six tools: `search`, `show`, `citations`, `references`, `similar` and `fetch`.
`search` covers Semantic Scholar, arXiv, OpenReview, OpenAlex and PubMed by default; `PAPER_SEARCH_SOURCES` in `.env` chooses the sources and their default, including ones plugins add.
`fetch` returns a paper's outline and full text section by section, each result under about 40,000 characters, with a figure index, and rendered figure pages from a cached copy.
Every `fetch` names a route: `ml` (arXiv first) for arXiv and OpenReview papers and ML conferences and journals, or `ai4bio` (PubMed Central and the publisher first, preprints after) for journal articles with a DOI, PubMed or PMC records, and bioRxiv; `PAPER_FETCH_ORDER_ML` and `PAPER_FETCH_ORDER_AI4BIO` set each route's sources.

To deploy it, put this directory on your server, open your coding agent in it and say **"Deploy paper-server."**
The agent follows [AGENTS.md](AGENTS.md): it installs the environment, checks the tools against a known paper, connects the server to the access path you choose, installs a systemd service and gives you the endpoint to register in your MCP clients.

The server has no authentication of its own; run it behind your own authenticated proxy, a private network or an SSH tunnel.
