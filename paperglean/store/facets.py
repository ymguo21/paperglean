"""Queries on topic facets: the topic_facets and topic_facet_builds tables."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from paperglean.store.base import StoreBase
from paperglean.store.records import FacetBuild, TopicFacet


@dataclass(frozen=True)
class FacetRow:
    """One facet of a rebuild, for `replace_topic_facets`."""

    id: int | None  # the stored facet it continues, or None for a new one
    centroid: bytes  # encoded unit centroid
    members: int
    keywords: list[str]
    source: str = "discovered"
    declared_id: str | None = None
    label: str | None = None  # a declared facet's name


class FacetQueries(StoreBase):
    """Each topic's facets, kept across rebuilds under stable ids."""

    def topic_facets(self, topic_id: str) -> list[TopicFacet]:
        """The topic's active (not retired) facets, by id."""
        return [
            TopicFacet(
                id=row["id"], topic_id=row["topic_id"], source=row["source"], centroid=row["centroid"],
                members=row["members"], keywords=json.loads(row["keywords_json"]), label=row["label"],
                created_on=row["created_on"], declared_id=row["declared_id"],
            )
            for row in self.conn.execute(
                """
                SELECT id, topic_id, source, centroid, members, keywords_json, label, created_on, declared_id
                FROM topic_facets WHERE topic_id = ? AND retired_on IS NULL ORDER BY id
                """,
                (topic_id,),
            )
        ]

    def facet_build(self, topic_id: str) -> FacetBuild | None:
        row = self.conn.execute(
            """
            SELECT topic_id, built_on, embedding_model, dim, members, declared FROM topic_facet_builds
            WHERE topic_id = ?
            """,
            (topic_id,),
        ).fetchone()
        if row is None:
            return None
        return FacetBuild(
            topic_id=row["topic_id"], built_on=row["built_on"], embedding_model=row["embedding_model"],
            dim=row["dim"], members=row["members"], declared=row["declared"],
        )

    def replace_topic_facets(
        self, topic_id: str, facets: Sequence[FacetRow], *,
        built_on: date, embedding_model: str, dim: int, members: int, declared: str | None = None,
    ) -> list[int]:
        """Store a rebuild of a topic's facets in one transaction; returns their ids in order.

        Each `FacetRow` names the old facet it continues (`id`), or None for a new one. A continued facet keeps its id
        and creation date, and a discovered one its label; a declared facet's label is its name. A new facet gets
        the next id, which no facet had before because facets are never deleted. The topic's active facets that no
        row continues are retired, so cards that name them still resolve. `declared` is the signature of the
        declared facets the build used.
        """
        day = built_on.isoformat()
        ids = []
        with self.transaction() as conn:
            kept = {row.id for row in facets if row.id is not None}
            for (facet_id,) in conn.execute(
                "SELECT id FROM topic_facets WHERE topic_id = ? AND retired_on IS NULL", (topic_id,),
            ).fetchall():
                if facet_id not in kept:
                    conn.execute("UPDATE topic_facets SET retired_on = ? WHERE id = ?", (day, facet_id))
            for row in facets:
                keywords_json = json.dumps(row.keywords, ensure_ascii=False)
                if row.id is None:
                    cursor = conn.execute(
                        """
                        INSERT INTO topic_facets (
                            topic_id, source, centroid, members, keywords_json, label, created_on, declared_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (topic_id, row.source, row.centroid, row.members, keywords_json, row.label, day,
                         row.declared_id),
                    )
                    ids.append(cursor.lastrowid)
                else:
                    conn.execute(
                        """
                        UPDATE topic_facets SET centroid = ?, members = ?, keywords_json = ?,
                            label = CASE WHEN source = 'declared' THEN ? ELSE label END
                        WHERE id = ?
                        """,
                        (row.centroid, row.members, keywords_json, row.label, row.id),
                    )
                    ids.append(row.id)
            conn.execute(
                """
                INSERT INTO topic_facet_builds (topic_id, built_on, embedding_model, dim, members, declared)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (topic_id) DO UPDATE SET built_on = excluded.built_on,
                    embedding_model = excluded.embedding_model, dim = excluded.dim, members = excluded.members,
                    declared = excluded.declared
                """,
                (topic_id, day, embedding_model, dim, members, declared),
            )
        return ids
