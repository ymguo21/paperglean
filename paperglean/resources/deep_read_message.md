Use the `{explain_skill}` skill to explain this paper. Write in {output_language}.
Get the full text with `uv run paperglean --user {user_id} paper fetch {ref}`.
When you give the paper its score, and whenever the score changes later, record it with `uv run paperglean --user {user_id} deep-read score {ref} <1-5> --reason "<the reason, in one line>"`; when I give my own score, record that with `--by reader`.
When I ask to archive this paper, use the `{archive_skill}` skill.

Card (automatic screening; may contain errors):
Ref: {ref}
User ID: {user_id}
Title: {title}
URL: {url}
arXiv ID: {arxiv_id}
Venue: {venue}
Paper date: {date}
Contribution type: {classification} ({profile})

Gist: {gist}
Problem: {problem}
Idea: {idea}
Contribution: {contribution}
