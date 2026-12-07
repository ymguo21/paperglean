"""Queries on topic facets: the topic_facets and topic_facet_builds tables."""

import json
from collections.abc import Sequence
from datetime import date

from paperglean.store.base import StoreBase
from paperglean.store.records import FacetBuild, TopicFacet


class FacetQueries(StoreBase):
    """Each topic's facets, kept across rebuilds under stable ids."""

    def topic_facets(self, topic_id: str) -> list[TopicFacet]:
        """The topic's active (not retired) facets, by id."""
        return [
            TopicFacet(
                id=row["id"], topic_id=row["topic_id"], source=row["source"], centroid=row["centroid"],
                members=row["members"], keywords=json.loads(row["keywords_json"]), label=row["label"],
                created_on=row["created_on"],
            )
            for row in self.conn.execute(
                """
                SELECT id, topic_id, source, centroid, members, keywords_json, label, created_on
                FROM topic_facets WHERE topic_id = ? AND retired_on IS NULL ORDER BY id
                """,
                (topic_id,),
            )
        ]

    def facet_build(self, topic_id: str) -> FacetBuild | None:
        row = self.conn.execute(
            "SELECT topic_id, built_on, embedding_model, dim, members FROM topic_facet_builds WHERE topic_id = ?",
            (topic_id,),
        ).fetchone()
        if row is None:
            return None
        return FacetBuild(
            topic_id=row["topic_id"], built_on=row["built_on"], embedding_model=row["embedding_model"],
            dim=row["dim"], members=row["members"],
        )

    def replace_topic_facets(
        self, topic_id: str, facets: Sequence[tuple[int | None, bytes, int, list[str]]], *,
        built_on: date, embedding_model: str, dim: int, members: int,
    ) -> list[int]:
        """Store a rebuild of a topic's discovered facets in one transaction; returns their ids in order.

        `facets` holds (id of the old facet it continues or None, encoded centroid, members, keywords). A continued
        facet keeps its id, label and creation date; a new one gets the next id, which no facet had before because
        facets are never deleted. The topic's active discovered facets that no new facet continues are retired, so
        cards that name them still resolve.
        """
        day = built_on.isoformat()
        ids = []
        with self.transaction() as conn:
            kept = {facet_id for facet_id, *_ in facets if facet_id is not None}
            for (facet_id,) in conn.execute(
                "SELECT id FROM topic_facets WHERE topic_id = ? AND source = 'discovered' AND retired_on IS NULL",
                (topic_id,),
            ).fetchall():
                if facet_id not in kept:
                    conn.execute("UPDATE topic_facets SET retired_on = ? WHERE id = ?", (day, facet_id))
            for facet_id, centroid, count, keywords in facets:
                keywords_json = json.dumps(keywords, ensure_ascii=False)
                if facet_id is None:
                    cursor = conn.execute(
                        """
                        INSERT INTO topic_facets (topic_id, source, centroid, members, keywords_json, created_on)
                        VALUES (?, 'discovered', ?, ?, ?, ?)
                        """,
                        (topic_id, centroid, count, keywords_json, day),
                    )
                    ids.append(cursor.lastrowid)
                else:
                    conn.execute(
                        "UPDATE topic_facets SET centroid = ?, members = ?, keywords_json = ? WHERE id = ?",
                        (centroid, count, keywords_json, facet_id),
                    )
                    ids.append(facet_id)
            conn.execute(
                """
                INSERT INTO topic_facet_builds (topic_id, built_on, embedding_model, dim, members)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (topic_id) DO UPDATE SET built_on = excluded.built_on,
                    embedding_model = excluded.embedding_model, dim = excluded.dim, members = excluded.members
                """,
                (topic_id, day, embedding_model, dim, members),
            )
        return ids
