"""Save the independently selected native model's results independently of packaging."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent
def read(n):return json.loads((R/n).read_text(encoding="utf8"))
def main():
    choice=read("FINAL-SELECTION.json");run=read("full-training/RESULT.json");r=read("final-evaluation/RESULT.json")
    h,q,c=r["historical"],r["fresh_qa"],r["fresh_code"]
    candidate=Path(choice["selected"])
    native=f"""# Dense 1B native evaluation

Orrery grew from 537,997,312 to 1,009,856,512 dense parameters. This checkpoint includes the quality-selected workstation adapter, the RX-trained feed-forward update and full-parameter Adafactor training. Node1 also completed a separate 256-step full-model continuation from the same initial tensors. A fixed 80/20 weight average tied the workstation on every development measure, so the workstation checkpoint was selected.

| Strict check | Historical regression | Independent fresh test |
| --- | ---: | ---: |
| Correct answer after model-generated source lookup | {h['grounded_facts']}/14 | {q['grounded_correct']}/14 |
| Missing fact investigated and reported unknown | {h['researched_abstentions']}/4 | {q['researched_abstentions']}/4 |
| Correct direct answer without lookup | {h['direct_correct']}/2 | {q['direct_without_lookup']}/2 |
| Working repair from one native edit | {h['frozen_repairs']}/4 | {c['functional_repairs']}/4 |
| Working controls preserved and completed | {h['working_completed']}/4 | {c['working_completed']}/4 |

The selected model passed {h['harder_repairs']}/{h['harder_cases']} additional held-out repair diagnostics. Labels come from actual tool calls, source lookups and tests executed in WASI. The RTX training trajectory used {run['input_tokens']:,} input tokens and {run['target_tokens']:,} supervised tokens over {run['total_steps']:,} logical updates. A test-worker startup timeout required recovery from step 384. The terminal checkpoint includes its optimizer state. The additional rank-16 pass was deferred to preserve the round's verification window.

[Selected checkpoint configuration]({candidate.relative_to(R).as_posix()}/config.json) · [Exact model selection](FINAL-SELECTION.json) · [Full evaluation records](final-evaluation/RESULT.json)
"""
    (R/"NATIVE-RESULTS.md").write_text(native,encoding="utf8")
if __name__=="__main__":main()
