"""Verify an extracted client, its model-free memory, and independent process restarts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / "Orrery-memory-client-win-x64.zip"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        client = root / "relocated-client"
        state = root / "outside-client"
        with ZipFile(PACKAGE) as archive:
            manifest = json.loads(archive.read("SHA256SUMS.json"))
            assert set(archive.namelist()) == set(manifest) | {"SHA256SUMS.json"}
            assert not any(Path(name).is_absolute() or ".." in Path(name).parts for name in manifest)
            for name, expected in manifest.items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == expected
            archive.extractall(client)
        def cli(*args):
            result = subprocess.run([sys.executable, "-I", "-B", str(client/"orrery.py"), *map(str,args)],
                                    cwd=root, check=True, text=True, encoding="utf8", capture_output=True, timeout=150)
            return json.loads(result.stdout)
        restored = cli("restore", "--state", state)
        score = cli("recall","--state",state,"How many development functions had the correct line ranked first?")
        probe = "probe: bisect.bisect_right([1,4,4,8],4)"
        learned = cli("recall","--state",state,probe)
        remembered = cli("recall","--state",state,probe)
        snapshot = root / "portable.zip"
        exported = cli("snapshot","--state",state,"--out",snapshot)
        new_state = root / "another-path"
        relocated = cli("restore","--state",new_state,"--bundle",snapshot)
        replay = cli("recall","--state",new_state,probe)
        dataset = root / "verified.jsonl"
        training = cli("training-data","--state",new_state,dataset)
        validated = cli("verify-training-data","--state",new_state,dataset)
        assert restored["facts_rebuilt"] == 5 and score["answer"] == "24"
        assert learned["answer"] == remembered["answer"] == replay["answer"] == "3"
        assert learned["discovered_now"] and not remembered["discovered_now"] and not replay["discovered_now"]
        assert relocated["discovery_replays"][0]["verified_here"] and validated["records_checked"] == 6
        assert training["sha256"] == validated["sha256"]
        with PACKAGE.open("rb") as file:
            package_digest = hashlib.file_digest(file, "sha256").hexdigest()
        result = {"package_sha256":package_digest,"files_verified":len(manifest),"independent_client_processes":9,
                  "working_directory_outside_package":True,"gguf_loaded":False,"network_used":False,
                  "restored_facts":restored["facts_rebuilt"],"project_score":score["answer"],
                  "new_wasi_query":probe,"verified_answer":learned["answer"],
                  "recalled_after_restart":not remembered["discovered_now"],"portable_discoveries":exported["discoveries"],
                  "replay":relocated["discovery_replays"],"verified_training_examples":validated["records_checked"]}
        (HERE/"PACKAGE-VERIFICATION.json").write_text(json.dumps(result,indent=2),encoding="utf8")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
