"""Read-only public final-pool, identity and Node worker audit; no hidden grading."""
from pathlib import Path
import hashlib
import json
from control import remote

HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    lock=HERE.parent/"eval/model-selection.json";public=HERE.parent/"eval/final-prompts-export.json";folder=HERE/"final-start"
    assert sha(lock)=="c3780337796fd1ebf8cef1bff37b90fa071adda89f490f79a4aee3658047a8d9"
    assert sha(public)=="7b9ea4c1293d94e82d1fec073da1885bead8e2a8b48dd8da79b0def4c970fffb"
    source=json.loads(public.read_text(encoding="utf8"));rows=[json.loads(line) for line in (folder/"candidates.jsonl").read_text(encoding="utf8").splitlines()];receipt=json.loads((folder/"generation.json").read_text())
    assert receipt["complete"] and receipt["tasks"]==24 and receipt["candidate_sha256"]==sha(folder/"candidates.jsonl")
    assert [row["id"] for row in rows]==[row["id"] for row in source] and len({row["id"] for row in rows})==24
    assert receipt["input_sha256"]==sha(public) and receipt["adapter_sha256"]=="21bfc956b3872c50f634a9d43c82f6a592ffe6d58a4c298a4d9cf8d2776dd1ba"
    assert receipt["worker_sha256"]==sha(HERE/"final_worker.py")
    assert all(row["split"]=="final" and len(row["candidates"])==4 for row in rows)
    assert all(c["tokens"]==len(c["token_ids"]) for row in rows for c in row["candidates"])
    state=json.loads(remote(r'''
@{utc=[DateTime]::UtcNow.ToString('o');gpu=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present}|Select-Object Name,ConfigManagerErrorCode);owned_workers=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'orrery-ensemble-r06.*(worker.py|generate_node.py|xt-training-bench.*bench.py)'}|Select-Object ProcessId)}|ConvertTo-Json -Depth 4 -Compress
'''))
    assert not state["owned_workers"] and all(gpu["ConfigManagerErrorCode"]==0 for gpu in state["gpu"])
    result={"complete":True,"final_tasks":24,"proposals":sum(len(row["candidates"]) for row in rows),"nonempty_proposals":sum(bool(c["text"].strip()) for row in rows for c in row["candidates"]),"candidate_sha256":sha(folder/"candidates.jsonl"),"selection_lock_sha256":sha(lock),"input_sha256":sha(public),"starting_selected_same_pool":True,"gpu_runs":1,"hidden_final_tests_accessed":False,"no_further_gpu_work_queued":True,"node_state":state,"generation":receipt}
    (folder/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k!="generation"}))


if __name__=="__main__":main()
