"""Build a local GGUF and project-memory kit from artifacts already verified in this run."""
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def main():
    models = {}
    files = {"kit.py":HERE/"kit/kit.py","README.md":HERE/"kit/README.md",
             "orrery-project-memory.zip":HERE/"orrery-learned-memory.zip",
             "licenses/Orrery.txt":HERE.parent/"repair-round06/base-release/LICENSE"}
    for name, file in (("coding","orrery-538m-r08-line-f16"), ("memory-experiment","orrery-538m-r10-b-f16")):
        gguf = HERE/"export"/(file+".gguf")
        receipt_name = "export-receipt.json" if name == "coding" else file+".export.json"
        receipt = json.loads((HERE/"export"/receipt_name).read_text(encoding="utf8"))
        if receipt["artifact_sha256"] != sha(gguf):
            raise ValueError("Model does not match its verified export")
        arcname = "models/"+gguf.name
        models[name] = {"file":arcname,"sha256":receipt["artifact_sha256"],"alias":"orrery-"+name,
                        "status":"selected coding model" if name=="coding" else "experimental, withheld from promotion"}
        files[arcname] = gguf
    files["runner/sonder/service_control.py"] = HERE/"kit/service_control.py"
    files["runner/sonder/softcap_server.py"] = HERE/"sonder/softcap_server.py"
    for name in ("llama_cpu.py","llama-release.h"):
        files["runner/export/"+name] = HERE/"export"/name
    output = HERE/"Orrery-538M-Sonder-kit.zip"
    manifest = {name:sha(p) for name,p in files.items()}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        zpath = Path(tmp)/output.name
        with ZipFile(zpath,"w",compression=ZIP_DEFLATED,allowZip64=True) as archive:
            for name,path in files.items():
                archive.write(path,name,compress_type=ZIP_STORED if name.endswith(".gguf") else ZIP_DEFLATED)
            model_json = json.dumps(models,indent=2).encode()
            archive.writestr("models.json",model_json)
            manifest["models.json"] = hashlib.sha256(model_json).hexdigest()
            with ZipFile(HERE/"Orrery-memory-client-win-x64.zip") as client:
                for item in client.infolist():
                    data=client.read(item.filename)
                    name="client/"+item.filename
                    archive.writestr(name,data)
                    manifest[name]=hashlib.sha256(data).hexdigest()
            archive.writestr("SHA256SUMS.json",json.dumps(manifest,indent=2))
        with ZipFile(zpath) as archive:
            assert set(archive.namelist()) == set(manifest) | {"SHA256SUMS.json"}
            for name,expected in manifest.items():
                with archive.open(name) as file:
                    if hashlib.file_digest(file,"sha256").hexdigest() != expected:
                        raise ValueError(f"Archive checksum mismatch for {name}")
        zpath.replace(output)
    receipt = {"name":output.name,"sha256":sha(output),"bytes":output.stat().st_size,
               "verified_files":len(manifest),"models":models}
    (HERE/"KIT-RECEIPT.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
