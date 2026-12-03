"""Build and verify the standalone model-and-memory archive for the installed Windows runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED

HERE=Path(__file__).resolve().parent
ROUND=HERE.parent
WORK=ROUND.parent
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--gguf",type=Path,required=True);p.add_argument("--evaluation",type=Path,required=True)
    a=p.parse_args()
    export=json.loads(a.gguf.with_suffix(".json").read_text(encoding="utf8"));evaluation=json.loads(a.evaluation.read_text(encoding="utf8"))
    if export["sha256"]!=sha(a.gguf):raise ValueError("Export checksum mismatch")
    manifest={"alias":"orrery-dense-1b","file":"models/"+a.gguf.name,"sha256":export["sha256"],
              "parameters":export["parameters"],"status":"experimental training checkpoint",
              "evaluation_sha256":sha(a.evaluation),"fresh_qa":evaluation["fresh_qa"],"fresh_coding":evaluation["fresh_code"]}
    (HERE/"release.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    source=WORK/"orrery-round10/Orrery-538M-Sonder-kit.zip"
    prior=json.loads((WORK/"orrery-round10/KIT-RECEIPT.json").read_text(encoding="utf8"))
    if sha(source)!=prior["sha256"]:raise ValueError("Prior tested runtime kit changed")
    output=ROUND/"Orrery-1B-Sonder-kit.zip"
    tree={"kit.py":HERE/"kit.py","README.md":HERE/"README.md","release.json":HERE/"release.json",
          manifest["file"]:a.gguf,"project-memory.zip":HERE/"project-memory.zip","model-evaluation.json":a.evaluation,
          "licenses/CPython.txt":ROUND/"growth/data/CPython-LICENSE.txt",
          "MODEL-SOURCES.md":HERE/"SOURCES.md"}
    sums={}
    with tempfile.TemporaryDirectory(dir=ROUND) as tmp:
        dest=Path(tmp)/output.name
        with ZipFile(dest,"w",ZIP_DEFLATED,allowZip64=True) as target,ZipFile(source) as origin:
            for name in origin.namelist():
                if name.startswith(("client/","runner/","licenses/")):
                    content=origin.read(name);target.writestr(name,content);sums[name]=hashlib.sha256(content).hexdigest()
            for name,path in tree.items():
                target.write(path,name,compress_type=ZIP_STORED if name.endswith(".gguf") else ZIP_DEFLATED)
                sums[name]=sha(path)
            target.writestr("SHA256SUMS.json",json.dumps(sums,indent=2))
        with ZipFile(dest) as z:
            if set(z.namelist())!=set(sums)|{"SHA256SUMS.json"}:raise ValueError("Archive entry mismatch")
            for name,digest in sums.items():
                with z.open(name) as f:
                    if hashlib.file_digest(f,"sha256").hexdigest()!=digest:raise ValueError(name)
        dest.replace(output)
    result={"archive":output.name,"bytes":output.stat().st_size,"sha256":sha(output),"verified_files":len(sums),"model":manifest}
    (HERE/"KIT-RECEIPT.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k!="model"}))

if __name__=="__main__":main()
