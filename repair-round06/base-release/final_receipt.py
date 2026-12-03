"""Independent post-publication read-back; no remote mutations."""
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
gh = r"C:\Users\Nathan\AppData\Local\Microsoft\WinGet\Packages\GitHub.cli_Microsoft.Winget.Source_8wekyb3d8bbwe\bin\gh.exe"

def read(*arguments):
    result = subprocess.run([gh, *arguments], check=True, capture_output=True, text=True, timeout=45)
    return json.loads(result.stdout)

repository = read("repo", "view", "Krilliac/Orrery-Coder", "--json", "isPrivate")
release = read("api", "repos/Krilliac/Orrery-Coder/releases/466407863")
latest = read("api", "repos/Krilliac/Orrery-Coder/releases/latest")
main = read("api", "repos/Krilliac/Orrery-Coder/git/ref/heads/main")
tag = read("api", "repos/Krilliac/Orrery-Coder/git/ref/tags/dense-538m-round04-base")
before = json.loads((root / "pre-publication-state.json").read_text(encoding="utf-8"))
target = "e0e3f1cd90f5178e36218ce8b9dbe71bc4e8364c"
if not repository["isPrivate"] or release["draft"] or not release["prerelease"] or release["target_commitish"] != target:
    raise ValueError("Unexpected post-publication state")
tag_commit = tag["object"]
if tag_commit["type"] == "tag":
    tag_commit = read("api", "repos/Krilliac/Orrery-Coder/git/tags/" + tag_commit["sha"])["object"]
if tag_commit["type"] != "commit" or tag_commit["sha"] != target:
    raise ValueError("Release tag target mismatch")
(root / "github-receipt.json").write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
subprocess.run([sys.executable, str(root / "verify_remote_assets.py")], check=True)
proof = {
    "repository_private": repository["isPrivate"], "release_id": release["id"],
    "url": release["html_url"], "published_at": release["published_at"],
    "draft": release["draft"], "prerelease": release["prerelease"],
    "asset_count": len(release["assets"]), "tag_commit": tag_commit["sha"],
    "latest_release_unchanged": latest["id"] == before["latest_release"]["id"],
    "latest_release": {"id": latest["id"], "tag_name": latest["tag_name"]},
    "main_unchanged": main["object"]["sha"] == before["main_sha"],
    "main_sha": main["object"]["sha"],
    "all_28_assets_match_github_sha256_and_size": True,
    "full_restoration_sha256": "45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84"
}
(root / "published-receipt.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
print(json.dumps(proof))
if not proof["latest_release_unchanged"] or not proof["main_unchanged"]:
    raise ValueError("External latest/main state changed; inspect receipt")
