"""SQLite persistence for proposal revisions and atomic experiment registrations."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

from import_approved_rules import DIRECT, _experiment_session
from rule_classifier import classify_rule, parse_proposal, rule_topic
from rule_validator import canonical_digest, nonempty


class ExpansionStore:
    def __init__(self, path, expansion):
        self.path = Path(path).resolve()
        if ({"knowledge_v5", "knowledge_v6"} & {part.casefold() for part in self.path.parts}
                or any(self.path.is_relative_to(path) for path in expansion.input_paths)):
            raise ValueError("The expansion store requires a separate directory")
        self.expansion = expansion
        with self._connection(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS proposals (
                rule_id TEXT NOT NULL, revision INTEGER NOT NULL, state TEXT NOT NULL,
                value TEXT NOT NULL, note TEXT, approval_sha256 TEXT, PRIMARY KEY (rule_id, revision)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS versions (
                version INTEGER PRIMARY KEY, parent INTEGER REFERENCES versions(version),
                entries TEXT NOT NULL, sha256 TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS state (
                id INTEGER PRIMARY KEY CHECK (id = 1), baseline_sha256 TEXT NOT NULL,
                active INTEGER NOT NULL REFERENCES versions(version)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS proposal_attempts (
                id INTEGER PRIMARY KEY, rule_id TEXT NOT NULL, raw_response TEXT, error TEXT,
                diagnostics TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS proposal_search_cache (
                search_key TEXT PRIMARY KEY, candidates TEXT NOT NULL
            )""")
            db.execute("INSERT OR IGNORE INTO versions VALUES (0, NULL, '[]', ?)", (canonical_digest([]),))
            db.execute("INSERT OR IGNORE INTO state VALUES (1, ?, 0)", (expansion.baseline_hash,))
            if db.execute("SELECT baseline_sha256 FROM state WHERE id=1").fetchone()[0] != expansion.baseline_hash:
                raise ValueError("expansion_baseline_changed")

    @contextmanager
    def _connection(self, *, write=False):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        finally:
            db.close()

    @staticmethod
    def _proposal(row):
        if row is None:
            return None
        record = dict(row)
        record["value"] = json.loads(record["value"])
        return record

    def _latest(self, db, rule_id):
        return self._proposal(db.execute(
            "SELECT * FROM proposals WHERE rule_id=? ORDER BY revision DESC LIMIT 1", (rule_id,),
        ).fetchone())

    def _expect(self, db, rule_id, revision):
        previous = self._latest(db, rule_id)
        if revision is not None and (type(revision) is not int or revision < 1):
            raise ValueError("invalid_proposal_revision")
        if (previous["revision"] if previous else None) != revision:
            raise ValueError("proposal_revision_conflict")
        return previous

    def _save_proposal(self, db, rule_id, revision, state, value, *, note=None, approval_sha256=None):
        db.execute("INSERT INTO proposals VALUES (?, ?, ?, ?, ?, ?)",
                   (rule_id, (revision or 0) + 1, state, json.dumps(value, ensure_ascii=False), note, approval_sha256))
        return self._latest(db, rule_id)

    def get(self, rule_id):
        with self._connection() as db:
            return self._latest(db, rule_id)

    def list_proposals(self):
        with self._connection() as db:
            return [self._proposal(row) for row in db.execute("""
                SELECT p.* FROM proposals p
                JOIN (SELECT rule_id, MAX(revision) revision FROM proposals GROUP BY rule_id) latest
                USING (rule_id, revision) ORDER BY rule_id
            """)]

    def history(self, rule_id):
        with self._connection() as db:
            return [self._proposal(row) for row in db.execute(
                "SELECT * FROM proposals WHERE rule_id=? ORDER BY revision", (rule_id,),
            )]

    def _active(self, db):
        return db.execute("SELECT active FROM state WHERE id=1").fetchone()[0]

    @staticmethod
    def _entries(db, version):
        row = db.execute("SELECT entries, sha256 FROM versions WHERE version=?", (version,)).fetchone()
        if row is None:
            raise ValueError("unknown_experiment_version")
        entries = json.loads(row["entries"])
        if canonical_digest(entries) != row["sha256"]:
            raise ValueError("experiment_version_integrity_failure")
        return entries

    def _publish(self, db, parent, entries):
        cursor = db.execute("INSERT INTO versions (parent, entries, sha256) VALUES (?, ?, ?)",
                            (parent, json.dumps(entries, ensure_ascii=False), canonical_digest(entries)))
        version = cursor.lastrowid
        db.execute("UPDATE state SET active=? WHERE id=1", (version,))
        return version

    def _cached_search(self, search_key):
        with self._connection() as db:
            row = db.execute("SELECT candidates FROM proposal_search_cache WHERE search_key=?", (search_key,)).fetchone()
            return json.loads(row[0]) if row else None

    def generate(self, rule_id, llm, *, expected_revision=None, reuse_candidates=True):
        audit = {}
        try:
            value = self.expansion.propose(rule_id, llm, catalog=self.experiment_catalog(), audit=audit.update,
                                           cached_search=self._cached_search if reuse_candidates else None)
            return self.submit(rule_id, value, expected_revision=expected_revision)
        except Exception as error:
            if not audit.get("error"):
                audit["error"] = str(error)
            raise
        finally:
            with self._connection(write=True) as db:
                if "search_key" in audit:
                    db.execute("INSERT OR REPLACE INTO proposal_search_cache VALUES (?, ?)",
                               (audit["search_key"], json.dumps(audit["search_candidates"], ensure_ascii=False)))
                db.execute("INSERT INTO proposal_attempts (rule_id, raw_response, error, diagnostics) VALUES (?, ?, ?, ?)",
                           (rule_id, audit.get("raw_response"), audit.get("error"),
                            json.dumps({key: audit.get(key, {}) for key in ("budget", "metrics")})))

    def proposal_attempts(self, rule_id):
        with self._connection() as db:
            return [dict(row, diagnostics=json.loads(row["diagnostics"])) for row in db.execute(
                "SELECT * FROM proposal_attempts WHERE rule_id=? ORDER BY id", (rule_id,),
            )]

    def submit(self, rule_id, value, *, expected_revision=None):
        self.expansion.rule(rule_id)
        with self._connection(write=True) as db:
            self._expect(db, rule_id, expected_revision)
            version = self._active(db)
            entries = self._entries(db, version)
            if any(entry["rule_id"] == rule_id for entry in entries):
                raise ValueError("hold_active_registration_before_editing")
            catalog = self.expansion.project(entries, experiment=False, version=version)
            proposal = parse_proposal(value, catalog)
            classification = classify_rule(self.expansion.rule(rule_id), proposal, self.expansion.validator, catalog)
            row = self._save_proposal(db, rule_id, expected_revision, "pending", proposal)
            return {**row, "disposition": classification.disposition, "reasons": classification.reasons,
                    "duplicate_of": classification.duplicate_of}

    def approve(self, rule_id, *, expected_revision):
        with self._connection(write=True) as db:
            proposal = self._expect(db, rule_id, expected_revision)
            if proposal is None or proposal["state"] != "pending":
                raise ValueError("proposal_is_not_pending")
            version = self._active(db)
            entries = self._entries(db, version)
            self.expansion.ensure_new_registration(rule_id, entries)
            catalog = self.expansion.project(entries, experiment=False, version=version)
            _, _, approval = self.expansion.authorize(rule_id, proposal["value"], catalog)
            return self._save_proposal(db, rule_id, expected_revision, "approved", proposal["value"],
                                       approval_sha256=approval["decision_sha256"])

    def hold(self, rule_id, reason, *, expected_revision):
        if not nonempty(reason):
            raise ValueError("hold_reason_required")
        with self._connection(write=True) as db:
            proposal = self._expect(db, rule_id, expected_revision)
            if proposal is None:
                raise ValueError("unknown_proposal")
            version = self._active(db)
            entries = self._entries(db, version)
            removed = next((entry for entry in entries if entry["rule_id"] == rule_id), None)
            if removed:
                created_module = removed["proposal"]["module"]["existing_id"] is None
                remaining = [entry for entry in entries if entry["rule_id"] != rule_id
                             and (not created_module or entry["module_id"] != removed["module_id"])]
                self._publish(db, version, remaining)
            return self._save_proposal(db, rule_id, expected_revision, "held", proposal["value"], note=reason)

    def register(self, rule_id, *, expected_revision):
        with self._connection(write=True) as db:
            proposal = self._expect(db, rule_id, expected_revision)
            if proposal is None or proposal["state"] != "approved":
                raise ValueError("proposal_is_not_approved")
            value = proposal["value"]
            version = self._active(db)
            entries = self._entries(db, version)
            self.expansion.ensure_new_registration(rule_id, entries)
            catalog = self.expansion.project(entries, experiment=False, version=version)
            ref, binding, approval = self.expansion.authorize(rule_id, value, catalog)
            if proposal["approval_sha256"] != approval["decision_sha256"]:
                raise ValueError("proposal_clinical_approval_changed")
            mid = value["module"]["existing_id"]
            if mid and value["lookup_mode"] == DIRECT:
                experiment = self.expansion.project(entries, experiment=True, version=version)
                if not any(row["id"] == mid for row in experiment["modules"]):
                    raise ValueError("module_is_not_available_for_experiment")
            number = db.execute("SELECT MAX(version) FROM versions").fetchone()[0] + 1 + max(
                (int(suffix) for item in self.expansion.catalog["knowledge_items"]
                 if (suffix := item["id"].removeprefix("KN_")).isdigit()), default=0,
            )
            entry = {"rule_id": rule_id, "proposal_revision": expected_revision, "proposal": value,
                     "rule_topic": list(rule_topic(self.expansion.rule(rule_id))),
                     "knowledge_id": f"KN_{number:03}", "module_id": mid or f"EDU_EXT_{number:03}",
                     "binding": binding, "evidence_ref": ref, "approval": approval}
            new_version = self._publish(db, version, [*entries, entry])
            return {**entry, "version": new_version, "experiment_eligible": value["lookup_mode"] == DIRECT}

    def versions(self):
        with self._connection() as db:
            return {"active": self._active(db), "versions": [dict(row) for row in db.execute(
                "SELECT version, parent, sha256 FROM versions ORDER BY version",
            )]}

    def rollback(self, version):
        if type(version) is not int:
            raise ValueError("invalid_experiment_version")
        with self._connection(write=True) as db:
            entries = self._entries(db, version)
            for entry in entries:
                latest = self._latest(db, entry["rule_id"])
                if (latest is None or latest["state"] != "approved" or latest["revision"] != entry["proposal_revision"]
                        or latest["approval_sha256"] != entry["approval"]["decision_sha256"]):
                    raise ValueError("experiment_version_contains_superseded_approval")
            self.expansion.verify_version(entries)
            db.execute("UPDATE state SET active=? WHERE id=1", (version,))
        return version

    def review_catalog(self):
        with self._connection() as db:
            version = self._active(db)
            return self.expansion.project(self._entries(db, version), experiment=False, version=version)

    def experiment_catalog(self):
        with self._connection() as db:
            version = self._active(db)
            return self.expansion.project(self._entries(db, version), experiment=True, version=version)

    @contextmanager
    def planning_session(self, *, retriever=None):
        with _experiment_session(self.expansion, self.experiment_catalog(), retriever=retriever) as session:
            yield session
