"""Daily research paper discovery and screening."""


def _configure_paper_tools() -> None:
    """Register PaperGlean as the paper tools' host before any paper module reads it."""
    from paperglean.papers import host
    from paperglean.paths import shared_paths

    def card_lookup(ref, user):
        from paperglean.paper_tools import card_lookup as lookup

        return lookup(ref, user)

    host.configure(host.Host(
        state_dir=lambda: shared_paths().directory,
        login_command="Run `paperglean openreview-login` in a terminal.",
        card_lookup=card_lookup,
        search_setting="search.sources in settings.yaml",
    ))


_configure_paper_tools()
