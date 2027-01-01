"""Bounded, model-driven development sessions with real tool receipts and verified grades."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

from orrery import formats
from orrery.coder_references import ReferenceLibrary
from orrery.tool_calibration import confidence_report, load_calibrator, model_identity, score_results
from orrery.tool_eval_taxonomy import classify_tool_episode, format_taxonomy_markdown, tally_failure_categories
from orrery.tool_protocol import ACTIONS, CONFIDENCE, TOOL_SYSTEM, observation_content, parse_action, wire
from orrery.workspace_tools import WorkspaceTools


def run_episode(actor, request, tools, library, max_actions=12, *, recover_literal_edits=False, recovery_actor=None):
    """The actor supplies every action. Only host receipts create tool observations."""
    if not 1<=max_actions<=32:
        raise ValueError("Action budget must be between 1 and 32")
    messages=[{"role":"system","content":TOOL_SYSTEM},{"role":"user","content":request}]
    events=[]
    repeats=Counter()
    completion=None
    stop="action_budget"
    recovery_attempts=0
    constructed_recoveries=0
    applied_recoveries=0
    for turn in range(max_actions):
        started=time.monotonic()
        try:
            raw=actor(messages)
        except ValueError as exc:
            stop="generation_error: "+str(exc)[:200]
            break
        event={"turn":turn+1,"raw":raw[:8192],"seconds":round(time.monotonic()-started,4)}
        events.append(event)
        try:
            action=parse_action(raw)
        except ValueError as exc:
            event["error"]=str(exc)
            recovered=None
            if recover_literal_edits and recovery_attempts==0:
                from orrery.tool_edit_recovery import recover_literal_edit
                proposal=recovery_actor or getattr(actor,"recover_code",None)
                recovery=recover_literal_edit(raw,str(exc),request,events[:-1],proposal)
                event["edit_recovery"]=recovery
                recovery_attempts+=int(recovery["attempted"])
                recovered=recovery["action"]
            if recovered is not None:
                action=recovered
                constructed_recoveries+=1
                event["action_origin"]="assisted_literal_edit"
                messages.extend([{"role":"assistant","content":raw[:512].replace("<","[") or "(empty)"},
                    {"role":"user","content":"Optional harness intervention: an ordinary-code generation from the same loaded model reconstructed the following literal edit after your malformed JSON. This is assisted, not a raw model action. Continue from its actual tool receipt and verify with tests."}])
            else:
                # A formatting failure is visible to the model but never dispatched.
                safe=raw[:512].replace("<","[")
                messages.extend([{"role":"assistant","content":safe or "(empty)"},
                                 {"role":"user","content":formats.tool_call_correction_message()}])
                if sum("error" in item for item in events)>=3:
                    stop="invalid_actions"
                    break
                continue
        event["action"]=action
        messages.append({"role":"assistant","content":wire(action)})
        if action["tool"]=="final":
            args=action["args"]
            completion={"status":args.get("status","complete"),"message":args["answer"],
                        "answer":args.get("result",{}),"confidence":CONFIDENCE[args["confidence"]]}
            stop="model_final"
            break
        if action["tool"]=="docs":
            receipt=library.lookup(action["args"])
        else:
            receipt=tools.run(action)
        event["observation"]=receipt
        if event.get("action_origin")=="assisted_literal_edit" and receipt.get("ok"):
            applied_recoveries+=1
        result=observation_content(receipt)
        messages.append({"role":"tool","content":result})
        signature=(wire(action),result)
        repeats[signature]+=1
        if repeats[signature]>=3:
            stop="repeated_action_with_same_result"
            break
    episode={"request":request,"events":events,"completion":completion,"stop":stop,
            "model_selected_actions":sum("action" in e and e.get("action_origin")!="assisted_literal_edit" for e in events)}
    if recover_literal_edits:
        episode.update(harness_mode="recover-literal-edits-v1",literal_edit_recovery_enabled=True,recovery_generation_attempts=recovery_attempts,
                       assisted_edit_attempts=constructed_recoveries,assisted_edits=applied_recoveries,
                       assistance_used=constructed_recoveries>0)
    return episode


def reward_for(episode, grade):
    """Score the independently graded final state. Exploration alone earns no success."""
    success=bool(grade["passed"])
    outcome=1.0 if success else -1.0
    p=(episode["completion"] or {}).get("confidence")
    brier=(float(p)-float(success))**2 if isinstance(p,(int,float)) else None
    return {"objective_success":success,"outcome_reward":outcome,"brier":brier,
            "confidence_adjusted_reward":round(outcome-(brier if brier is not None else 0),4)}


def open_judge(assets):
    # The optional, pinned WASM distribution is outside the model environment.
    # It is selected by the session owner, never through a model tool argument.
    optional=assets/"wasm"/"runtime-env"/"Lib"/"site-packages"
    if optional.is_dir() and str(optional) not in sys.path:
        # Never put a directory that resolves outside the assets bundle on the host import path.
        base=assets.resolve()
        if base not in optional.resolve().parents:
            raise ValueError(f"{optional} resolves outside the assets directory {assets}")
        sys.path.append(str(optional))
    from orrery.wasm_python_eval import WasmPythonJudge
    return WasmPythonJudge(assets/"wasm"/"runtime")


def make_actor(model_path,device,max_tokens,*,recover_literal_edits=False):
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.coder_chat import generate_responses
    from orrery.train_lm import place_model_on_device
    token=PreTrainedTokenizerFast.from_pretrained(model_path,local_files_only=True)
    model=OrreryForCausalLM.from_pretrained(model_path,local_files_only=True)
    place_model_on_device(model,torch.device(device),"cpu" if model.config.use_engram else "off")
    model.tie_weights()
    def actor(messages):
        # Keep the original task and the most recent complete action/observation pairs.
        m=list(messages)
        while True:
            try:
                return generate_responses(model,token,[m],device,max_new_tokens=max_tokens,tool_mode=True)[0]
            except ValueError as exc:
                if "exceeding the model context" not in str(exc) or len(m)<6:
                    raise
                m=m[:2]+m[4:]
    if recover_literal_edits:
        def recover_code(messages):
            # Reuse this exact model/tokenizer. Do not drop source or diagnostics
            # to squeeze an oversized recovery prompt into context.
            return generate_responses(model,token,[messages],device,max_new_tokens=max_tokens,tool_mode=False)[0]
        actor.recover_code=recover_code
    return actor


def main():
    import orrery.tool_bench as bench
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    p.add_argument("--max-actions",type=int,default=12)
    p.add_argument("--max-new-tokens",type=int,default=192)
    p.add_argument("--model-id",help="Identity label; defaults to the model directory name or frozen calibrator label")
    p.add_argument("--calibration",type=Path,help="Frozen development-only confidence calibrator for this exact checkpoint")
    p.add_argument("--recover-literal-edits",action="store_true",help="Optional labelled once-per-episode coding recovery; requires a matching-mode calibrator")
    args=p.parse_args()
    harness_mode="recover-literal-edits-v1" if args.recover_literal_edits else "unassisted"
    calibrator=load_calibrator(args.calibration,args.model,args.model_id,harness_mode=harness_mode) if args.calibration else None
    identity=(dict(calibrator["applied_model_identity"]) if calibrator else
              model_identity(args.model,args.model_id or args.model.resolve().name))
    identity["path"]=str(args.model.resolve())
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    actor=make_actor(args.model,args.device,args.max_new_tokens,**({"recover_literal_edits":True} if args.recover_literal_edits else {}))
    reports=[]
    judge=open_judge(args.assets.resolve())
    try:
        for task in bench.tasks():
            with tempfile.TemporaryDirectory(dir=out,prefix="session-") as tmp:
                root=Path(tmp)
                files=bench.materialize(task,root)
                tools=WorkspaceTools(root,allowed_files=files,test_runner=bench.public_test_runner(task,judge))
                ep=run_episode(actor,task.prompt,tools,ReferenceLibrary.for_workspace(root,files),args.max_actions,
                               **({"recover_literal_edits":True} if args.recover_literal_edits else {}))
                grade=bench.grade(task,root,judge,events=ep["events"],completion=ep["completion"])
                grade["failure_category"]=classify_tool_episode(
                    passed=bool(grade["passed"]),events=ep["events"],allowed_tools=ACTIONS,
                    stop=ep["stop"],completion=ep["completion"])
                reward=reward_for(ep,grade)
                forecast=confidence_report(grade.get("confidence"),calibrator)
                reports.append(dict(id=task.id,grade=grade,reward=reward,stop=ep["stop"],confidence_calibration=forecast,
                                    harness_mode=harness_mode,assistance_used=bool(ep.get("assistance_used")),
                                    raw_model_success=bool(grade["passed"] and not ep.get("assistance_used")),
                                    failure_category=grade["failure_category"]))
                # Holdout traces are permanently labelled ineligible for training.
                trace=dict(split="evaluation_only",eligible_for_training=False,actor_kind="local-model",
                           model_identity=identity,harness_mode=harness_mode,episode=ep,grade=grade,reward=reward,confidence_calibration=forecast)
                (out/(task.id+".json")).write_text(json.dumps(trace,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    finally:
        judge.close()
    scores=[r["reward"]["brier"] for r in reports if r["reward"]["brier"] is not None]
    reliability = {}
    for band, probability in CONFIDENCE.items():
        group = [r for r in reports if r["grade"].get("confidence") == probability]
        hits = sum(r["grade"]["passed"] for r in group)
        reliability[band] = {"forecast":probability,"n":len(group),"passed":hits,
                             "observed_success_rate":hits/len(group) if group else None}
    summary={"suite":"independent-workspace-tools","fixture_sha256":bench.fixture_digest(),"tasks":len(reports),
             "split":"evaluation_only","eligible_for_training":False,"actor_kind":"local-model","model_identity":identity,
             "harness_mode":harness_mode,"passed":sum(r["raw_model_success"] for r in reports),
             "verified_passed_including_assistance":sum(r["grade"]["passed"] for r in reports),"confidence_coverage":len(scores),
             "brier":sum(scores)/len(scores) if scores else None,"confidence_bands":reliability,"results":reports,
             "confidence_audit":score_results(reports,calibrator)}
    passed=summary["passed"]
    total=summary["tasks"]
    summary["pass_rate"]=(passed/total) if total else None
    summary["failure_taxonomy"]=tally_failure_categories(r.get("failure_category") for r in reports)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    (out/"summary.md").write_text(format_taxonomy_markdown(
        "Tool-bench evaluation",passed=passed,total=total,pass_rate=summary["pass_rate"],
        counts=summary["failure_taxonomy"]),encoding="utf8")
    print(json.dumps({k:v for k,v in summary.items() if k!="results"}))


if __name__=="__main__":
    main()
