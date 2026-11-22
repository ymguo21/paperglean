# Calibrate quality

1. Run `paperflow quality-review --json`. If it fails, run `paperflow check`
   and resolve the cause before rerunning the report.
2. Present the agreement figures and `tau_q` suggestion first. Include Spearman
   correlation, the share of scores within one point, and the direction of the
   average score difference. Show classification and path breakdowns when
   informative. State the suggested threshold and reported effect on past
   card counts. If the report has insufficient ratings for a statistic or
   recommendation, say which result is unavailable and ask the user to rate
   more cards on the local page. See [Cards](cards.md).
3. Group disagreements of two points or more by scoring dimension or
   classification. For each group, show representative cards with the user's
   score and note, and the LLM's score and reason. The contribution type guides
   the originality and significance ratings, which determine the base score.
   The reason gives the base score, any soundness and presentation deductions,
   the step 3 preference adjustment with the matched item, and any cap at 2
   for major soundness concerns. Ask why the user's score differs and what
   made the discrepancy matter. Discuss `new_topic_candidates` for high-interest
   cards labeled **Other**, and low-interest
   papers assigned to a topic whose scope may be too broad. If the report has
   a comparison with mean reviewer scores, present it as additional context.
4. Translate the user's reasons into specific proposed edits.

   | Reason the user gives | Edit to propose |
   |---|---|
   | The overall admission threshold is too permissive or too strict | Adjust `tau_q` |
   | A recurring kind of contribution deserves a one-point bonus or deduction in step 3 | Add or revise `quality_preferences.prefer` or `quality_preferences.avoid` |
   | A recurring kind of paper should never appear on a card | Add a precise `negative_constraints` entry |
   | The topic label misses the scope the user intended | Refine the topic description. If the user wants a new topic, follow [Manage topics](topics.md). |

   Keep the scoring method in [`paperflow/resources/screen.md`](../paperflow/resources/screen.md) fixed.
5. Show the diff for `user/<user_id>/profile.yaml` and get the user's confirmation.
   Write the approved changes and run `paperflow check`. Verify profile
   validation and seed checks. If either fails, propose a corrected diff and
   confirm it before writing. Summarize which judgments changed the profile
   and which checks passed.
