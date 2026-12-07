"""Label a screened paper against the insights the reader already has in its topic.

The label rides on the screening call that already happens: the topic's known insights follow the paper in the
request's input, and the output schema gains an `insight` object. The rubric's instructions are untouched, so the
cached prefix of the prompt (the instructions) stays the same for every paper, and a plugin rubric works unchanged
as long as its schema is a JSON object with `properties` (its `insight` property is added the same way).
"""

import copy
from collections.abc import Sequence
from typing import Any

from paperglean.pipeline.insights import NEW, RELATIONS
from paperglean.store.records import Insight

INSIGHT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["statement", "relation", "known_id", "difference"],
    "properties": {
        "statement": {"type": "string"},
        "relation": {"type": "string", "enum": list(RELATIONS)},
        "known_id": {"type": ["integer", "null"]},
        "difference": {"type": "string"},
    },
}

INSIGHT_INSTRUCTIONS = """\
<known_insights>
What the reader has already learned in the topic "{topic}", one insight per line as [id] statement:
{insights}
</known_insights>

Besides the screening above, fill `insight`:
- `statement`: the paper's own main insight as one sentence in English that holds apart from the setting it was
  shown in (the model, data, task or proof technique). State what is learned, not what was done.
- `relation` and `known_id`, judging by the insight and not by wording or setting:
  - "repeat": a known insight shown again, with nothing the reader would learn beyond it. `known_id` names it.
  - "new_setting": a known insight shown in a new setting, or refined (a new condition, bound, mechanism or
    limit). `known_id` names it.
  - "new": no known insight states it. `known_id` is null.
- `difference`: for "new_setting", what is new compared with the known insight, in one sentence in {language};
  otherwise an empty string."""


def insight_block(topic_name: str, insights: Sequence[Insight], output_language: str) -> str:
    """The text that follows the paper in the request's input."""
    lines = "\n".join(f"[{insight.id}] {' '.join(insight.statement.split())}" for insight in insights)
    return INSIGHT_INSTRUCTIONS.format(topic=" ".join(topic_name.split()), insights=lines, language=output_language)


def with_insight(schema: dict[str, Any]) -> dict[str, Any]:
    """The rubric's output schema with the required `insight` object added."""
    if not isinstance(schema.get("properties"), dict):
        raise ValueError("A rubric schema must have properties to label insights")
    labelled = copy.deepcopy(schema)
    labelled["properties"]["insight"] = copy.deepcopy(INSIGHT_SCHEMA)
    labelled["required"] = [*labelled.get("required", []), "insight"]
    return labelled


def check_insight(output: dict[str, Any], sent: Sequence[Insight]) -> None:
    """Validate the label beyond the schema: a known insight it names must be one that was sent.

    A "new" label never names one (a stray id is dropped). Raises ValueError, which retries the screening.
    """
    insight = output["insight"]
    insight["statement"] = " ".join(insight["statement"].split())
    if not insight["statement"]:
        raise ValueError("insight statement is empty")
    if insight["relation"] == NEW:
        insight["known_id"] = None
        insight["difference"] = ""
    elif insight["known_id"] not in {item.id for item in sent}:
        raise ValueError("insight names a known insight that was not sent")
