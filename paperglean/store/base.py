"""The connection and transaction helper that every query mixin builds on."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

# IN lists over many ids are bound in chunks of this size.
CHUNK = 500
# The topic a Card is shown under, for the alias `s` of `screenings`: the topic it was moved to when that topic was
# first activated (`relabeled_topic`), otherwise the one its Screening placed it under. It labels Cards only:
# Membership, selection, coverage and the Interest model read the Screening's own `topic_id` or none.
SHOWN_TOPIC = "COALESCE(s.relabeled_topic, s.topic_id)"


class StoreBase:
    """Hold the connection and group statements into transactions."""

    conn: sqlite3.Connection

    @contextmanager
    def transaction(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """Commit grouped writes on success and roll them back on failure."""
        if immediate:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            return
        self.conn.execute("SAVEPOINT paperglean_transaction")
        try:
            yield self.conn
            self.conn.execute("RELEASE paperglean_transaction")
        except BaseException:
            self.conn.execute("ROLLBACK TO paperglean_transaction")
            self.conn.execute("RELEASE paperglean_transaction")
            raise
