"""Transfer selected project sources and reproducible discoveries between machines."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from portable import snapshot


SCHEMA = "orrery-scoped-memory/2"
MAX_BYTES = 5 * 1024 * 1024


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def publish_new(staged, out):
    # Both operations publish the complete file and fail on a name collision.
    if os.name == "nt":
        staged.rename(out)
    else:
        out.hardlink_to(staged)


def archive_state(state, scope, out, discovery):
    """Export current sources and replayable queries. Neither database is copied."""
    if out.exists():
        raise FileExistsError(f"Snapshot already exists at {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".orrery-snapshot-") as temporary:
        root = Path(temporary)
        project = root / "project"
        project_manifest = snapshot(state / "catalog.json", scope, project)
        recipes = []
        if discovery.scope != scope:
            raise ValueError("Discovery scope does not match project")
        for registered in list(discovery.registry):
            if not registered["active"]:
                continue
            prefix = "probe: " if registered["kind"] == "wasi_probe" else "docs: "
            query = prefix + registered["canonical"]
            checked = discovery.lookup({"query": query})
            if checked.get("ok"):
                recipes.append({
                    "query": query, "answer": checked["knowledge"]["answer"],
                    "fingerprint": checked["discovery"]["source_fingerprint"],
                })
        transfer = {"schema": SCHEMA, "scope": scope, "modules": discovery.policy["modules"],
                    "project_manifest": file_hash(project / "manifest.json"), "discoveries": recipes}
        staged = root / "memory.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as z:
            z.writestr("memory.json", json.dumps(transfer, ensure_ascii=False))
            for name in ["manifest.json", *project_manifest["files"]]:
                z.write(project / name, f"project/{name}")
        publish_new(staged, out)
    return {"archive": str(out), "sha256": file_hash(out), "scope": scope,
            "project_facts": project_manifest["fact_rows"], "discoveries": len(recipes)}


def unpack(z, root):
    entries = z.infolist()
    if len(entries) > 68 or sum(e.file_size for e in entries) > MAX_BYTES:
        raise ValueError("Memory archive exceeds the supported size")
    seen = set()
    for item in entries:
        name = item.filename
        parts = name.split("/")
        if (PurePosixPath(name).is_absolute() or "\\" in name or ":" in name
                or any(not part or part in (".", "..") or part.endswith((".", " "))
                       or PureWindowsPath(part).is_reserved() for part in parts)
                or stat.S_ISLNK(item.external_attr >> 16) or name.casefold() in seen):
            raise ValueError("Unexpected archive path")
        seen.add(name.casefold())
        target = root.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with z.open(item) as source, target.open("xb") as dest:
            shutil.copyfileobj(source, dest)


@contextmanager
def read_bundle(path, scope):
    if path.is_dir():
        yield path, {"discoveries": [], "modules": None}
        return
    with tempfile.TemporaryDirectory(prefix="orrery-memory-in-") as tmp:
        root = Path(tmp)
        with ZipFile(path) as archive:
            unpack(archive, root)
        if (root / "memory.json").is_file():
            transfer = json.loads((root / "memory.json").read_text(encoding="utf8"))
            recipes = transfer.get("discoveries")
            if (transfer.get("schema") != SCHEMA or transfer.get("scope") != scope
                    or set(p.name for p in root.iterdir()) != {"project", "memory.json"}
                    or not isinstance(recipes, list) or len(recipes) > 32
                    or transfer.get("project_manifest") != file_hash(root / "project/manifest.json")):
                raise ValueError("Invalid scoped memory manifest")
            for item in recipes:
                if (not isinstance(item, dict) or set(item) != {"query","answer","fingerprint"}
                        or not isinstance(item["query"], str) or len(item["query"]) > 240
                        or not item["query"].startswith(("docs: ", "probe: "))
                        or not isinstance(item["answer"], str) or len(item["answer"]) > 512):
                    raise ValueError("Invalid discovery record")
            yield root / "project", transfer
        elif (root / "bundle-orrery/manifest.json").is_file():
            yield root / "bundle-orrery", {"discoveries": [], "modules": None}
        else:
            raise ValueError("Unrecognized memory archive")
