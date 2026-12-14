"""Isolated, replay-only administration of synthetic education releases."""

from contextlib import closing
from copy import copy
from datetime import datetime, timezone
from hashlib import sha256
from hmac import compare_digest
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel

from import_approved_rules import Expansion, FileAuthority, _experiment_session, plan_synthetic
from knowledge_v6_store import ExpansionStore
from instructor_connector import load_bundle, MAX_FILES
from prepare_knowledge_v5 import BASE, write_new
from rule_classifier import classify_rule
from rule_validator import RuleValidator, revision_digest
from education_guide_generator import _unique_json_object
from education_guide_review import EducationGuideReview
from run_demo001_education_experiment import ExperimentGenerator, SYNTHETIC_SCOPE, generation_context


LIMIT = 4 * 1024 * 1024
REQUIRED = {"rulebase.json", "release_record.json"}
ALLOWED = REQUIRED | {"rule_unit.schema.json", "common.schema.json"}


class ReleaseRegistry:
    def __init__(self, root, store_factory):
        self.root = Path(root).resolve()
        if {"knowledge_v5", "knowledge_v6", "instructor_rules"} & {part.casefold() for part in self.root.parts}:
            raise ValueError("admin_state_requires_separate_directory")
        self.root.mkdir(parents=True, exist_ok=True)
        self.store_factory = store_factory
        with closing(self.connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS releases (id TEXT PRIMARY KEY, label TEXT, active INTEGER DEFAULT 0)")

    def connect(self):
        db = sqlite3.connect(self.root / "registry.sqlite")
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def decode(data):
        return json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique_json_object)

    def upload(self, raw):
        if not raw or len(raw) > LIMIT:
            raise ValueError("invalid_zip_size")
        with TemporaryDirectory() as temp:
            bundle_path = Path(temp) / "release.zip"
            bundle_path.write_bytes(raw)
            try:
                load_bundle(bundle_path)
            except (OSError, BadZipFile, KeyError, TypeError, AttributeError) as error:
                raise ValueError("invalid_release_bundle") from error

        files = {}
        try:
            with ZipFile(BytesIO(raw)) as archive:
                entries = archive.infolist()
                if len(entries) > MAX_FILES or sum(info.file_size for info in entries) > LIMIT:
                    raise ValueError("invalid_zip_size")
                for info in entries:
                    path = PurePosixPath(info.filename)
                    if path.is_absolute() or ".." in path.parts or "\\" in info.filename or ":" in info.filename:
                        raise ValueError("invalid_zip_path")
                    if info.is_dir() or path.name not in ALLOWED:
                        continue
                    if path.name in files:
                        raise ValueError("duplicate_zip_member")
                    files[path.name] = archive.read(info)
        except (BadZipFile, RuntimeError, NotImplementedError) as error:
            raise ValueError("invalid_release_zip") from error
        if not REQUIRED <= files.keys():
            raise ValueError("missing_release_members")
        try:
            rulebase, release = (self.decode(files[name]) for name in ("rulebase.json", "release_record.json"))
            validator = RuleValidator(rulebase, release)
            if not validator.release_valid or not validator.rules or any(
                validator.released_rules[key]["revision_sha256"] != revision_digest(rule)
                for key, rule in validator.rules.items()
            ):
                raise ValueError("invalid_release_revision_or_approval")
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError("invalid_release_documents") from error
        key = sha256(raw).hexdigest()
        manifest = {name: sha256(data).hexdigest() for name, data in files.items()}
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM releases WHERE id=?", (key,)).fetchone() is None:
                target = self.root / key
                with TemporaryDirectory(dir=self.root) as temp:
                    staged = Path(temp) / key
                    staged.mkdir()
                    for name, data in files.items():
                        (staged / name).write_bytes(data)
                    write_new(staged / "manifest.json", manifest)
                    (staged / "release.zip").write_bytes(raw)
                    if not target.exists():
                        staged.rename(target)
                self.verify(key)
                db.execute("INSERT INTO releases (id,label) VALUES (?,?)", (key, release["release_id"]))
        return {"id": key, "label": release["release_id"]}

    def verify(self, key):
        path = self.root / key
        try:
            raw = (path / "release.zip").read_bytes()
            if sha256(raw).hexdigest() != key:
                raise ValueError("release_integrity_failure")
            load_bundle(path / "release.zip")
            manifest = self.decode((path / "manifest.json").read_bytes())
            with ZipFile(BytesIO(raw)) as archive:
                expected = {PurePosixPath(info.filename).name: sha256(archive.read(info)).hexdigest()
                            for info in archive.infolist() if not info.is_dir()
                            and PurePosixPath(info.filename).name in ALLOWED}
            if manifest != expected or not REQUIRED <= expected.keys() or any(
                sha256((path / name).read_bytes()).hexdigest() != digest for name, digest in expected.items()
            ):
                raise ValueError("release_integrity_failure")
        except (OSError, BadZipFile) as error:
            raise ValueError("release_integrity_failure") from error
        return path

    def releases(self):
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute("SELECT * FROM releases ORDER BY label,id")]

    def select(self, key):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM releases WHERE id=?", (key,)).fetchone():
                raise ValueError("unknown_release")
            self.verify(key)
            db.execute("UPDATE releases SET active=(id=?)", (key,))
        return key

    def store(self, expected=None):
        with closing(self.connect()) as db:
            row = db.execute("SELECT id FROM releases WHERE active=1").fetchone()
        if row is None:
            raise ValueError("no_active_release")
        key = row["id"]
        if expected is not None and key != expected:
            raise ValueError("active_release_changed")
        return key, self.store_factory(self.verify(key))


class OfflineRetriever:
    def search(self, rule, facts, catalog, permitted, grants, **options):
        if permitted:
            raise ValueError("saved_candidate_search_required")
        return [], []


class Replay:
    def __init__(self, path):
        self.path = path

    def generate(self, prompt, **options):
        try:
            return self.path.read_text(encoding="utf-8-sig")
        except FileNotFoundError as error:
            raise ValueError("saved_model_response_required") from error


class DirectGuideReplay:
    def generate(self, prompt):
        return '{"sections":[]}'


class Mutation(BaseModel):
    action: str
    revision: int | None = None
    version: int | None = None
    reason: str = ""
    proposal: dict | None = None


class MockAuthority(FileAuthority):
    """Keep mock decisions in the demo registry, separate from clinician files."""

    def __init__(self, source_records, candidate_permissions, database):
        super().__init__(source_records, source_records, candidate_permissions=candidate_permissions)
        self.database = database
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS mock_decisions (rule_id TEXT PRIMARY KEY, decision TEXT)")

    def __call__(self, rule_id):
        source, _ = super().__call__(rule_id)
        with closing(sqlite3.connect(self.database)) as db:
            row = db.execute("SELECT decision FROM mock_decisions WHERE rule_id=?", (rule_id,)).fetchone()
        return source, json.loads(row[0]) if row else None

    def approve(self, store, rule_id, revision):
        pending = store.get(rule_id)
        if not pending or pending["state"] != "pending" or pending["revision"] != revision:
            raise ValueError("mock_requires_current_pending_proposal")
        expansion = store.expansion
        proposal = pending["value"]
        source, prior = self(rule_id)
        expansion._source(expansion.rule(rule_id), source, proposal["lookup_mode"])
        if proposal["lookup_mode"] != "direct_lookup":
            raise ValueError("mock_requires_direct_lookup")
        binding = expansion.binding(rule_id, proposal, source)
        if prior and any(prior.get(key) != value for key, value in binding.items()):
            raise ValueError("mock_decision_already_bound_to_another_proposal")
        decision = prior or {**binding, "scope": SYNTHETIC_SCOPE, "decision": "APPROVE_SYNTHETIC_EXPERIMENT",
                             "role": "CLINICIAN", "duplicate_checked": True,
                             "reviewed_by": "MOCK_SYNTHETIC_ONLY",
                             "reviewed_at": datetime.now(timezone.utc).isoformat()}
        preview = copy(expansion)
        preview.authority = lambda _: (source, decision)
        preview.authorize(rule_id, proposal, store.review_catalog())
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("INSERT OR IGNORE INTO mock_decisions VALUES (?, ?)", (rule_id, json.dumps(decision)))
        return store.approve(rule_id, expected_revision=revision)


def compare_guides(store):
    current = store.experiment_catalog()
    baseline = store.expansion.project([], experiment=True, version=0)
    patient = {"subject_id": "SYN-V6-COMPARE", "hadm_id": "SYN-1"}
    prediction = dict(patient, readmission_probability=0.1)
    discharge = dict(patient, synthetic_test_only=True, patient_release_enabled=False,
                     confirmed_facts={"confirmed_heart_failure": True}, confirmed_data={})

    def render(catalog):
        with _experiment_session(store.expansion, catalog) as (planner, context):
            planned, evidence = plan_synthetic(store.expansion, planner, context, patient, prediction, discharge)
            evidence, withheld = generation_context(evidence, planned)
            generator = ExperimentGenerator(context, DirectGuideReplay())
            generator._hybrid = True
            workflow = EducationGuideReview(generator)
            draft = workflow.generator.generate(evidence)
            review = workflow.review_rules(draft, evidence)
            rendered = {row["knowledge_id"]: row for section in draft.get("sections", [])
                        for row in section["evidence"]}
            return {"draft": draft, "review_status": review["status"], "withheld_modules": withheld,
                    "evidence": rendered}

    before, after = render(baseline), render(current)
    old, new = before["evidence"], after["evidence"]
    mode = ("mock_approval_persistent_synthetic" if isinstance(store.expansion.authority, MockAuthority)
            else "internal_synthetic_existing_authorization")
    return {"mode": mode, "patient_release_enabled": False,
            "before": before, "after": after, "retained": sorted(old.keys() & new.keys()),
            "added": {key: new[key] for key in sorted(new.keys() - old.keys())},
            "missing": sorted(old.keys() - new.keys())}


def compare_mock_r0083(store):
    rule_id = "TEST2::R0083"
    pending = store.get(rule_id)
    if pending is None:
        raise ValueError("r0083_proposal_required")
    proposal = pending["value"]
    expansion = copy(store.expansion)
    source, _ = expansion.authority(rule_id)
    expansion._source(expansion.rule(rule_id), source, proposal["lookup_mode"])
    if proposal["lookup_mode"] != "direct_lookup":
        raise ValueError("r0083_direct_proposal_required")
    authority = expansion.authority
    expansion.authority = lambda key: (source, {
        **expansion.binding(rule_id, proposal, source), "scope": "internal_synthetic_education_generation",
        "decision": "APPROVE_SYNTHETIC_EXPERIMENT", "role": "CLINICIAN", "duplicate_checked": True,
        "reviewed_by": "MOCK_ONLY_TMP_DEMO", "reviewed_at": "2020-01-01T00:00:00Z",
    }) if key == rule_id else authority(key)
    with TemporaryDirectory(prefix="v6-mock-demo-") as temp:
        isolated = ExpansionStore(Path(temp) / "demo.sqlite", expansion)
        row = isolated.submit(rule_id, proposal)
        row = isolated.approve(rule_id, expected_revision=row["revision"])
        isolated.register(rule_id, expected_revision=row["revision"])
        result = compare_guides(isolated)
    return dict(result, mode="mock_approval_temporary_db_only")


def create_app(registry, token, replay_factory):
    from fastapi.templating import Jinja2Templates

    if not token:
        raise ValueError("HEARTLINK_ADMIN_TOKEN is required")
    security = HTTPBasic()

    def authenticate(credentials: HTTPBasicCredentials = Depends(security)):
        if credentials.username != "admin" or not compare_digest(credentials.password.encode(), token.encode()):
            raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Basic"})

    def write_guard(x_heartlink_admin: str = Header(default="")):
        if x_heartlink_admin != "1":
            raise HTTPException(403, "Missing admin request header")

    app = FastAPI(dependencies=[Depends(authenticate)], docs_url=None, redoc_url=None, openapi_url=None)
    templates = Jinja2Templates(directory=str(Path(__file__).with_name("templates")))

    @app.middleware("http")
    async def no_store(request, call_next):
        length = request.headers.get("content-length", "")
        if request.method == "POST" and (not length.isdecimal() or int(length) > LIMIT + 65536):
            response = JSONResponse({"detail": "invalid_request_length"}, status_code=413)
        else:
            response = await call_next(request)
        response.headers.update({"Cache-Control": "no-store", "X-Frame-Options": "DENY",
                                 "X-Content-Type-Options": "nosniff"})
        return response

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/")
    def dashboard(request: Request):
        return templates.TemplateResponse(request=request, name="knowledge_admin.html")

    @app.get("/api/releases")
    def releases():
        return registry.releases()

    @app.post("/api/releases", dependencies=[Depends(write_guard)])
    def upload(file: UploadFile = File(...)):
        return registry.upload(file.file.read(LIMIT + 1))

    @app.post("/api/releases/{key}/select", dependencies=[Depends(write_guard)])
    def select(key: str):
        return {"active": registry.select(key)}

    @app.get("/api/rules")
    def rules(q: str = ""):
        key, store = registry.store()
        catalog = store.experiment_catalog()
        validator = store.expansion.validator
        rows = []
        for rid, rule in validator.rules.items():
            if q.casefold() not in f'{rid} {rule.get("guide_category")} {rule.get("action")}'.casefold():
                continue
            reasons, _ = validator.validate(rule)
            if not reasons:
                source, _ = store.expansion.authority(rid)
                for mode in ("direct_lookup", "rag_detail"):
                    try:
                        store.expansion._source(rule, source, mode)
                        break
                    except ValueError:
                        continue
                else:
                    reasons = ("v6_source_permission_or_original_unverified",)
            rows.append({"id": rid, "category": rule.get("guide_category"), "reasons": reasons})
        return {"release": key, "rules": rows, "versions": store.versions(),
                "approval_mode": "mock" if isinstance(store.expansion.authority, MockAuthority) else "clinician",
                "counts": {name: {"baseline": len(store.expansion.catalog[name]), "active": len(catalog[name])}
                           for name in ("knowledge_items", "modules")}}

    @app.get("/api/rules/{rule_id}")
    def detail(rule_id: str):
        key, store = registry.store()
        rule, proposal = store.expansion.rule(rule_id), store.get(rule_id)
        catalog = store.experiment_catalog()
        items = [row for row in catalog["knowledge_items"] if row.get("instructor_rule", {}).get("rule_id") == rule_id]
        goals = [goal for module in catalog["modules"] for goal in module.get("v6_education_goals", [])
                 if goal["knowledge_id"] in {item["id"] for item in items}]
        classification = (classify_rule(rule, proposal["value"], store.expansion.validator, store.review_catalog())
                          if proposal else None)
        return {"release": key, "rule": rule, "proposal": proposal, "history": store.history(rule_id),
                "knowledge": items, "goals": goals,
                "duplicate_of": classification.duplicate_of if classification and not items else None,
                "withheld": catalog["knowledge_expansion_v6"]["withheld"].get(rule_id)}

    @app.get("/api/knowledge")
    def knowledge(q: str):
        _, store = registry.store()
        return [{key: item.get(key) for key in ("id", "title", "canonical_owner_module_id")}
                for item in store.experiment_catalog()["knowledge_items"]
                if q.strip() and q.strip().casefold() in " ".join(
                    str(item.get(key, "")) for key in ("id", "title", "candidate_knowledge_summary_ko")).casefold()][:30]

    @app.post("/api/rules/{rule_id}", dependencies=[Depends(write_guard)])
    def mutate(rule_id: str, data: Mutation, x_release_id: str = Header(...)):
        key, store = registry.store(x_release_id)
        if data.action == "generate":
            return store.generate(rule_id, replay_factory(key, rule_id), expected_revision=data.revision)
        if data.action == "submit":
            return store.submit(rule_id, data.proposal, expected_revision=data.revision)
        if data.action == "hold":
            return store.hold(rule_id, data.reason, expected_revision=data.revision)
        if data.action == "approve":
            if isinstance(store.expansion.authority, MockAuthority):
                raise ValueError("clinician_approval_unavailable_in_mock_mode")
            return store.approve(rule_id, expected_revision=data.revision)
        if data.action == "mock_approve" and isinstance(store.expansion.authority, MockAuthority):
            return store.expansion.authority.approve(store, rule_id, data.revision)
        if data.action == "register":
            return store.register(rule_id, expected_revision=data.revision)
        raise ValueError("unknown_action")

    @app.post("/api/rollback", dependencies=[Depends(write_guard)])
    def rollback(data: Mutation, x_release_id: str = Header(...)):
        _, store = registry.store(x_release_id)
        return {"active": store.rollback(data.version)}

    @app.get("/api/compare")
    def compare():
        _, store = registry.store()
        return compare_guides(store)

    @app.get("/api/compare/mock-r0083")
    def compare_mock():
        _, store = registry.store()
        return compare_mock_r0083(store)

    return app


def registry_from_env(bundle=None):
    root = Path(os.environ.get("HEARTLINK_ADMIN_STATE", ".local/knowledge-admin")).resolve()
    mock_mode = os.environ.get("HEARTLINK_V6_MOCK_APPROVAL") == "1"
    if mock_mode:
        root = root / "mock-synthetic"
    bundle = Path(bundle or os.environ.get("HEARTLINK_V5_BUNDLE", BASE / "knowledge_v5"))
    authorities = Path(os.environ.get("HEARTLINK_V6_AUTHORITY", ".local/v6_authority")).resolve()

    def store_factory(path):
        authority = authorities / path.name
        experiment_dir = root / "experiments" / path.name
        experiment_dir.mkdir(parents=True, exist_ok=True)
        approval = MockAuthority(authority / "source_permissions.json", authority / "candidate_permissions.json",
                                 experiment_dir / "mock-approvals.sqlite") if mock_mode else FileAuthority(
            authority / "source_permissions.json", authority / "clinical_decisions.json",
            candidate_permissions=authority / "candidate_permissions.json",
        )
        expansion = Expansion.from_files(path, bundle, approval, candidate_retriever=OfflineRetriever())
        return ExpansionStore(experiment_dir / "experiment.sqlite", expansion)

    return ReleaseRegistry(root, store_factory)


def app_from_env():
    authorities = Path(os.environ.get("HEARTLINK_V6_AUTHORITY", ".local/v6_authority")).resolve()
    return create_app(registry_from_env(), os.environ.get("HEARTLINK_ADMIN_TOKEN", ""),
                      lambda key, rule_id: Replay(authorities / key / "replay" / (rule_id.replace("::", "__") + ".json")))
