from pathlib import Path
import json
from round import HERE,OUT,read,sha

def make():
    result=read(OUT/'decision.json')
    dev={'parent':result['parent_development'],**result['development']}
    guard=result['function_guard'];cw=result['conditional_teacher_history'];ws=result['workspace']
    texts=['# Orrery 538M workspace-repair results','',
      'The round tested whether explicitly training on complete file edits, retests and final actions helps a dense 537,997,312-parameter Orrery repair small Python workspaces. The base is the prior instruction-tuned 538M checkpoint. Both candidates used the existing tool and inference code.', '',
      '## Unassisted workspaces','','Each model generated its own actions. The host exposed the same tools, limited each episode to twelve actions, and ran hidden behavior checks in CPython WASI. The checkpoint was chosen on the eight older development tasks before opening the new confirmation suite.','',
      '| Development checkpoint | Completed / 8 | Changed source | Changed source with passing verification |','|---|---:|---:|---:|']
    for label,d in dev.items():texts.append(f"| {label} | {d['passed']} | {d['changed']} | {d['changed_and_verified']} |")
    texts.extend(['',f"The selected training stage was **{result['chosen_stage']}**.",'',
                  '| Confirmation set | Parent | Candidate |','|---|---:|---:|'])
    for title,k in [('All new workspaces','all_ten'),('Exclude any full-function fingerprint match','exclude_any_full_function_match'),
                    ('Exclude substantive full-function matches','exclude_substantive_full_function_matches')]:
        a,b=ws['parent'][k],ws['candidate'][k]
        texts.append(f"| {title} | {a['passed']}/{a['tasks']} | {b['passed']}/{b['tasks']} |")
    texts+=['',f"The matched 24-task MBPP development regression check went from **{guard['parent']}/24** to **{guard['candidate']}/24**.",
      '', '## Edits with a supplied debugging history','',
      'This separate development probe supplies the earlier inspection and failing-test turns. It then asks each model to generate the next action from scratch. The 37 mutation trajectories were held out, although many underlying source problems appeared in predecessor training. Generated edits were applied and scored against the provider checks.','',
      '| Result / 37 | Parent | Candidate |','|---|---:|---:|']
    for k,title in [('valid_json','Valid tool JSON'),('edit_proposed','Proposed an edit'),('source_changed','Actually changed source'),('exact_reference_source','Matched reference implementation'),('all_provider_passed','Passed all provider checks')]:
        v=cw['totals'][k];texts.append(f"| {title} | {v['parent']} | {v['candidate']} |")
    texts+=['','## Training and provenance','',
      'The earlier 768-token configuration could retain only 198 of 902 replay edit targets and 28 of 893 final actions. This run used the native runtime prompt, a 2,048-token training context, and the actual 192-token action-generation allowance.',
      '', 'The warm-up used 3,112 training examples. The corrected second stage used 4,562 training and 474 validation examples. Its new material included 120 original training workspaces and 360 training-only natural-function mutations after overlap filtering. Each admitted repair failed before editing and passed afterward. NVIDIA OpenCodeInstruct provided the natural functions and tests under CC BY 4.0. [NVIDIA dataset](https://huggingface.co/datasets/nvidia/OpenCodeInstruct)',
      '', '| Stage | Updates | Input tokens | Assistant tokens | Peak GPU GiB | Initial / final validation CE |','|---|---:|---:|---:|---:|']
    for k,v in result['training'].items():
        texts.append(f"| {k} | {v['steps']:,} | {v['input_tokens']:,} | {v['assistant_tokens']:,} | {v['peak_vram_gib']:.2f} | {v['initial_validation_ce']:.4f} / {v['final_validation_ce']:.4f} |")
    texts+=['','An initial second-stage attempt was stopped after an audit found three shared upstream problem identities across its splits. The corrected run restarted from the warm-up checkpoint. Its training and validation sets share zero tracked source identities, normalized requests or conversation prefixes. One nested helper occurs in different replay problems. Four of ten confirmation tasks contain a function fingerprint also seen in predecessor training; the six-task row excludes all four.',
            '', 'The decision required at least two additional passes on the ten workspaces, at least one additional pass on the stricter subset, and a function score at least as high as the parent.',
            '', 'The candidate met the tool-release threshold.' if result['qualifies_for_tool_release'] else 'The candidate stayed experimental because it fell short of the tool-release threshold.']
    (HERE/'RESULTS.md').write_text('\n'.join(texts)+'\n',encoding='utf8')
    print(HERE/'RESULTS.md')
if __name__=='__main__':make()
