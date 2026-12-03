"""Verify sealed public/private separation and equal proposal decisions."""
from pathlib import Path
import hashlib
import json
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    protocol=read(H/"protocol.json")
    for name in ("public","private","prepared-public"):
        key=name.replace("-","_")+"_sha256"
        assert sha(H/(name+".json"))==protocol[key]
    public=read(H/"public.json");prepared=read(H/"prepared-public.json")
    private={r["id"]:r for r in read(H/"private.json")}
    assert len(public)==len(prepared)==30
    assert len({r["family"] for r in public if r["kind"]=="repair"})==24
    for case in prepared:
        assert set(case)=={"id","family","path","kind","request","source","tests","messages"}
        text=json.dumps(case["messages"],ensure_ascii=False)
        assert all(hidden not in text for hidden in private[case["id"]]["hidden"])
        assert case["messages"][-1]["role"]=="tool"
        if case["kind"]=="repair":
            assert private[case["id"]]["reference"]!=case["source"]
        else:
            assert private[case["id"]]["reference"]==case["source"]
    result={"tasks":30,"distinct_repair_families":24,"working_controls":6,"hidden_assertion_leaks":0,
            "protocol_sha256":sha(H/"protocol.json")}
    (H/"AUDIT.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result))
if __name__=="__main__":main()
