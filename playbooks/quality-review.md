# Calibrate quality

1. Run `paperglean quality-review --json`. On failure, run `paperglean check`, resolve the cause, and rerun.
2. Present agreement metrics and the `tau_q` suggestion first: Spearman correlation, share within 1 point, direction of average score difference, informative profile/classification/path breakdowns (`by_profile` groups stored screenings by the contribution profile that scored them, including profiles no longer selected), and the suggested threshold with its effect on past card counts. If ratings are insufficient for any metric or recommendation, state which is unavailable and ask the user to rate more cards on the local page ([Cards](cards.md)).
3. Group disagreements (>=2 points) by scoring dimension or classification. For each group, show representative cards with user score/note and LLM score/reason (contribution type guides originality/significance -> base score; `reason` notes base score, soundness/presentation deductions, step 3 preference +/-1 with matched item, and any cap at 2 for major soundness concerns). Ask why the user's score differs and what mattered. Also discuss `new_topic_candidates` (high-interest **Other** cards, grouped by their `cluster`; to turn them into topics, use [Discover emerging interests](discover.md), which groups them into themes), low-interest papers assigned to an overly broad topic, and any mean reviewer-score comparison as extra context.
4. Map the user's reasons to edits (keep the scoring method in [`paperglean/resources/screen.md`](../paperglean/resources/screen.md) fixed):

   | User reason | Proposed edit |
   |---|---|
   | Overall admission threshold is too permissive or too strict | Adjust `tau_q` |
   | Recurring contribution type deserves +/-1 in step 3 | Add or revise `quality_preferences.prefer` / `avoid` |
   | A whole field is judged against the wrong bar (e.g. AI4Science papers scored as ML) | Propose enabling or writing a contribution profile in `screening.profiles` (`user/<user_id>/settings.yaml`, [Screening rubrics](../docs/rubrics.md)); it affects only papers screened from then on |
   | Recurring paper type should never appear on a card | Add a precise `negative_constraints` entry |
   | Topic label misses intended scope | Refine topic `description` (for a new topic, use [Manage topics](topics.md)) |

5. Show the diff for `user/<user_id>/profile.yaml`, get confirmation, write, and run `paperglean check` to verify profile validation and seeds. If either fails, confirm a corrected diff before writing. Summarize which judgments drove the edits and which checks passed.
