"""Label a screened paper against the theses the reader already knows in its topic.

The label rides on the screening call that already happens: the topic's theses follow the paper in the request's
input, and the output schema gains a `thesis` object. The rubric's instructions are untouched, so the cached
prefix of the prompt (the instructions) is the same for every paper, and a plugin rubric works unchanged as long as
its schema is a JSON object with `properties` (its `thesis` property is added the same way).
"""

import copy
from collections.abc import Sequence
from typing import Any

from paperglean.pipeline.theses import NEW, RELATIONS
from paperglean.store.records import Thesis

THESIS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["thesis_id", "new_thesis", "relation", "adds"],
    "properties": {
        "thesis_id": {"type": ["integer", "null"]},
        "new_thesis": {"type": "string"},
        "relation": {"type": "string", "enum": list(RELATIONS)},
        "adds": {"type": "string"},
    },
}

# What a thesis is, shared by the screening label and the calls that group and tidy a topic's theses.
THESIS_DEFINITION = """\
A thesis is the claim a researcher would use to summarise a line of work in one sentence: a section heading in a
survey, or the point of a talk. Several papers a year can be instances of one thesis. It is written in the field's
own terms and keeps the phenomenon and the family of models it is about; it drops the particular task, data
assumption and proof technique of any one paper."""

THESIS_INSTRUCTIONS = """\
<known_theses>
What the reader already knows in the topic "{topic}", as theses. Each line is [id] thesis, followed by what the
most recent papers on it added:
{theses}
</known_theses>

Besides the screening above, fill `thesis`. """ + THESIS_DEFINITION + """
- `thesis_id`: the known thesis the paper's main claim is an instance of, or null when it is an instance of none.
- `new_thesis`: when `thesis_id` is null, the new thesis the paper starts, in English, at the same grain as the
  known ones (not a restatement of this paper's result); otherwise an empty string.
- `relation`:
  - "new": the paper's main claim is an instance of no known thesis.
  - "advance": it changes or sharpens what the reader believes about the thesis: a limit or failure case, a
    mechanism, or a result that unifies or clearly strengthens earlier ones.
  - "variant": the same thesis for another model class, task, data assumption or proof technique; afterwards the
    reader believes what they believed before.
  - "repeat": nothing beyond what the papers already on the thesis showed.
- `adds`: what this paper adds to the thesis, in one sentence in {language}."""


def thesis_block(topic_name: str, theses: Sequence[Thesis], output_language: str) -> str:
    """The text that follows the paper in the request's input."""
    lines = []
    for thesis in theses:
        lines.append(f"[{thesis.id}] {' '.join(thesis.statement.split())}")
        lines.extend(f"  - added: {' '.join(line.split())}" for line in thesis.recent)
    return THESIS_INSTRUCTIONS.format(
        topic=" ".join(topic_name.split()), theses="\n".join(lines), language=output_language,
    )


def with_thesis(schema: dict[str, Any]) -> dict[str, Any]:
    """The rubric's output schema with the required `thesis` object added."""
    if not isinstance(schema.get("properties"), dict):
        raise ValueError("A rubric schema must have properties to label theses")
    labelled = copy.deepcopy(schema)
    labelled["properties"]["thesis"] = copy.deepcopy(THESIS_SCHEMA)
    labelled["required"] = [*labelled.get("required", []), "thesis"]
    return labelled


def check_thesis(output: dict[str, Any], sent: Sequence[Thesis]) -> None:
    """Validate the label beyond the schema; raises ValueError, which retries the screening.

    "new" names no known thesis and proposes one; any other relation names a thesis that was sent.
    """
    label = output["thesis"]
    label["new_thesis"] = " ".join(label["new_thesis"].split())
    label["adds"] = " ".join(label["adds"].split())
    if label["relation"] == NEW:
        label["thesis_id"] = None
        if not label["new_thesis"]:
            raise ValueError("a new thesis must be stated")
    elif label["thesis_id"] not in {thesis.id for thesis in sent}:
        raise ValueError("the label names a thesis that was not sent")
    else:
        label["new_thesis"] = ""
