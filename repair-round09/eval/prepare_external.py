"""Prepare supplied cases as public/private arrays with strict WASI consistency proofs."""
import argparse
from pathlib import Path
import tempfile
from common import H, TOOL_SYSTEM, WorkspaceTools, judge_open, observation_content, read, runner, sha, wire, write
from score import validate_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases",type=Path,help="Merged source/reference/tests/extra_tests authoring array")
    parser.add_argument("--public",type=Path)
    parser.add_argument("--private",type=Path)
    parser.add_argument("--benchmark-label",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(H):parser.error("Output must remain inside eval/")
    if args.cases:
        raw = read(args.cases)
        secrets = {r["id"]:r for r in raw}
    elif args.public and args.private:
        raw = read(args.public)
        secrets = {r["id"]:r for r in read(args.private)}
    else:parser.error("Use --cases or --public plus --private")
    if len({r["id"] for r in raw})!=len(raw):raise ValueError("Duplicate case ID")
    args.out.mkdir(parents=True,exist_ok=False)
    public,private,prepared,proof = [],[],[],[]
    judge = judge_open()
    try:
        with tempfile.TemporaryDirectory(dir=args.out) as directory:
            for row in raw:
                secret = secrets[row["id"]]
                reference = secret["reference"].replace('\r\n','\n')
                source = row["source"].replace('\r\n','\n')
                kind = row.get("kind","working_control" if reference==source else "repair")
                if kind not in {"repair","working_control"}:raise ValueError("Unknown kind")
                hidden = secret.get("hidden",secret.get("extra_tests"))
                if not hidden:raise ValueError("Extra behavior assertions required")
                case = {key:row[key] for key in ("id","family","request","path","tests")}
                case.update(kind=kind,source=source)
                validate_case(case)
                original = judge.check(source,case["tests"])
                good = judge.check(reference,case["tests"]+hidden)
                if not good["passed"] or original["passed"]!=(kind=="working_control"):
                    raise ValueError((case["id"],"Oracle consistency failed;case not dropped",original,good))
                if kind=="working_control" and not judge.check(source,hidden)["passed"]:
                    raise ValueError("Working source fails hidden behavior")
                root = Path(directory)/case["id"]
                root.mkdir()
                file = (root/case["path"]).resolve()
                if not file.is_relative_to(root.resolve()):raise ValueError("Unsafe case path")
                file.parent.mkdir(parents=True,exist_ok=True)
                file.write_bytes(source.encode())
                tools = WorkspaceTools(root,allowed_files=[case["path"]],test_runner=runner(case,judge))
                rd,tr = {"tool":"read","args":{"path":case["path"]}},{"tool":"tests","args":{}}
                ro,to = tools.run(rd),tools.run(tr)
                if ro["stdout"]!=source or to["returncode"]!=(0 if kind=="working_control" else 1):raise ValueError("Tool observations mismatch")
                messages = [{"role":"system","content":TOOL_SYSTEM},{"role":"user","content":case["request"]},
                    {"role":"assistant","content":wire(rd)},{"role":"tool","content":observation_content(ro)},
                    {"role":"assistant","content":wire(tr)},{"role":"tool","content":observation_content(to)}]
                fixed = tools.run({"tool":"edit","args":{"path":case["path"],"old":source,"new":reference}})
                if not fixed["ok"] or file.read_bytes()!=reference.encode():raise ValueError("Literal edit proof failed")
                public.append(case);prepared.append({**case,"messages":messages})
                private.append({"id":case["id"],"reference":reference,"hidden":hidden})
                proof.append({"id":case["id"],"original_public_passed":original["passed"],"reference_all_passed":True,"literal_edit_verified":True})
    finally:judge.close()
    write(args.out/"public.json",public);write(args.out/"private.json",private);write(args.out/"prepared-public.json",prepared)
    seal = {"split":"external","benchmark_label":args.benchmark_label,"tasks":len(public),"protocol_sha256":sha(H/"protocol.json"),
        "public_sha256":sha(args.out/"public.json"),"private_sha256":sha(args.out/"private.json"),"prepared_public_sha256":sha(args.out/"prepared-public.json"),
        "provenance_note":"WASI validates supplied source/assertion consistency;it does not itself establish independent oracle authorship or source novelty.","proof":proof}
    write(args.out/"seal.json",seal)
    print({k:v for k,v in seal.items() if k!="proof"})


if __name__=="__main__":main()
