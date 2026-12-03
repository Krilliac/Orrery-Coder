"""Validate GitHub's release receipt against every local upload artifact."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
receipt = json.loads((root / "github-receipt.json").read_text(encoding="utf-8-sig"))
assert receipt["id"] == 466407863
assert receipt["tag_name"] == "dense-538m-round04-base"
assert receipt["target_commitish"] == "e0e3f1cd90f5178e36218ce8b9dbe71bc4e8364c"
assert receipt["prerelease"] is True
expected = dict(manifest["assets"])
with (root / "manifest.json").open("rb") as stream:
    expected["manifest.json"] = {"size": (root / "manifest.json").stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
remote = {item["name"]: item for item in receipt["assets"]}
assert len(remote) == len(receipt["assets"]) == len(expected) == 28
assert set(remote) == set(expected), "Unexpected or absent remote assets"
verified = []
for name, local in sorted(expected.items()):
    path = root / name
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    assert path.stat().st_size == local["size"] and sha == local["sha256"], name + ": local mismatch"
    asset = remote[name]
    assert asset["state"] == "uploaded", name + ": upload incomplete"
    assert asset["size"] == local["size"], name + ": remote size mismatch"
    assert asset["digest"] == "sha256:" + sha, name + ": remote digest mismatch"
    verified.append({"name": name, "size": asset["size"], "sha256": sha, "asset_id": asset["id"]})
proof = {"release_id": receipt["id"], "url": receipt["html_url"], "draft": receipt["draft"], "prerelease": receipt["prerelease"], "all_28_assets_match_github_sha256_and_size": True, "assets": verified}
(root / "remote-verification.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
print(json.dumps({key: value for key, value in proof.items() if key != "assets"}))
