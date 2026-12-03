"""Check the published private release, then write final consumer-facing download details."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
REPO="Krilliac/Orrery-Coder"
TAG="dense-538m-round04-base"


def api(path):
    return json.loads(subprocess.check_output(["gh","api","repos/"+REPO+path]))


def main():
    base=HERE.parent/"base-release"
    manifest=json.loads((base/"manifest.json").read_text(encoding="utf8"))
    assert api("")["private"] is True
    release=api("/releases/tags/"+TAG)
    assert release["tag_name"]==TAG and release["prerelease"] and not release["draft"]
    assert release["target_commitish"]==manifest["target_commit"]
    expected={**manifest["assets"],"manifest.json":{"size":(base/"manifest.json").stat().st_size,
              "sha256":hashlib.sha256((base/"manifest.json").read_bytes()).hexdigest()}}
    by_name={a["name"]:a for a in release["assets"]}
    assert set(expected)==set(by_name) and len(by_name)==len(release["assets"])
    for name,spec in expected.items():
        remote=by_name[name]
        assert remote["state"]=="uploaded" and remote["size"]==spec["size"]
        assert remote["digest"]=="sha256:"+spec["sha256"], name
    identity={"repository":REPO,"private":True,"release_url":release["html_url"],"tag":TAG,
        "source_commit":release["target_commitish"],"published_at":release["published_at"],
        "remote_retrievable_verified":True,"verified_remote_assets":len(expected),
        "parts":len(manifest["model"]["parts"]),"restored_weights_sha256":manifest["model"]["sha256"],
        "bytes":manifest["model"]["size"],"manifest_sha256":expected["manifest.json"]["sha256"]}
    (HERE/"BASE_AVAILABILITY.json").write_text(json.dumps(identity,indent=2)+"\n",encoding="utf8")
    readme=HERE/"README.md"
    paragraphs=readme.read_text(encoding="utf8").split("\n\n")
    index=next(i for i,p in enumerate(paragraphs) if p.startswith("The exact parent is"))
    paragraphs[index]=(f"The exact parent is available in the [private base prerelease]({release['html_url']}). "
        "Download its assets together and run `python restore_model.py` in that directory. "
        "Keep the restored parent there and point the inference worker's model path at it. "
        f"All {len(expected)} remote asset sizes and SHA-256 digests were verified. "
        "`BASE_AVAILABILITY.json` records the published identity.")
    readme.write_text("\n\n".join(paragraphs),encoding="utf8")
    print(json.dumps(identity))


if __name__=="__main__":
    main()
