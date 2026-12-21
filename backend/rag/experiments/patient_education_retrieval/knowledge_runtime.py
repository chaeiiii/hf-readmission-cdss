"""Pin the active synthetic expansion for a single B request."""

from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from knowledge_api import registry_from_env
from prepare_knowledge_v5 import digest, write_new


def _with_ckd_history_counseling(catalog, grants):
    """Relax only the authorized baseline counseling rows in the request view."""
    if grants.source_reason("SRC_NIDDK_CKD", "direct_lookup") is not None:
        raise ValueError("ckd_history_counseling_source_not_authorized")

    projected = deepcopy(catalog)
    modules = [row for row in projected["modules"] if row["id"] == "EDU_09b"]
    knowledge_ids = {"KN_004", "KN_022", "KN_027"}
    items = [row for row in projected["knowledge_items"] if row["id"] in knowledge_ids]
    if len(modules) != 1 or len(items) != len(knowledge_ids):
        raise ValueError("unexpected_ckd_history_catalog")
    for item in items:
        if (item["intended_use_after_approval"] != "direct_lookup"
                or {ref["source_id"] for ref in item["evidence_refs"]} != {"SRC_NIDDK_CKD"}
                or grants.item_reasons(item, "direct_lookup")):
            raise ValueError("unexpected_ckd_history_knowledge")

    for row in [*modules, *items]:
        scope = row["applicability"]
        if ("confirmed_ckd" not in scope["all_of"] or scope.get("any_of")):
            raise ValueError("unexpected_ckd_history_conditions")
        scope["all_of"].remove("confirmed_ckd")
        scope["any_of"] = ["confirmed_ckd", "ckd_history_counseling"]
    return projected


@contextmanager
def active_snapshot(bundle, *, registry=None):
    registry = registry if registry is not None else registry_from_env(bundle)
    release, store = registry.store()
    catalog = store.experiment_catalog()
    catalog["knowledge_expansion_v6"]["release_id"] = release
    chunks = bundle / "chunks.json"
    baseline_permissions = bundle / "permissions.json"
    base = json.loads(baseline_permissions.read_text(encoding="utf-8-sig"))
    hashes = store.expansion.input_hashes
    if (digest(baseline_permissions) != hashes[baseline_permissions.resolve()]
            or digest(chunks) != hashes[chunks.resolve()]):
        raise ValueError("expansion_baseline_changed")
    with TemporaryDirectory(prefix="heartlink-v6-request-") as directory:
        modules = Path(directory) / "catalog.json"
        permissions = Path(directory) / "permissions.json"
        projected = catalog
        if os.environ.get("HEARTLINK_V6_CKD_HISTORY_COUNSELING") == "1":
            projected = _with_ckd_history_counseling(catalog, store.expansion.grants)
        write_new(modules, projected)
        base["catalog_sha256"] = digest(modules)
        write_new(permissions, base)
        yield modules, permissions
        _, current = registry.store(expected=release)
        refreshed = current.experiment_catalog()
        refreshed["knowledge_expansion_v6"]["release_id"] = release
        if refreshed != catalog:
            raise ValueError("active_knowledge_snapshot_changed")
