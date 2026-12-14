"""Pin the active synthetic expansion for a single B request."""

from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from knowledge_api import registry_from_env
from prepare_knowledge_v5 import digest, write_new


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
        write_new(modules, catalog)
        base["catalog_sha256"] = digest(modules)
        write_new(permissions, base)
        yield modules, permissions
        _, current = registry.store(expected=release)
        refreshed = current.experiment_catalog()
        refreshed["knowledge_expansion_v6"]["release_id"] = release
        if refreshed != catalog:
            raise ValueError("active_knowledge_snapshot_changed")
