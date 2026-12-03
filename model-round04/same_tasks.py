"""Summarize the matched autonomous and supplied-history controls without exposing examples."""
from round import HERE,OUT,read,sha
from report import make
import json

def main():
    by_label={}
    summaries={}
    for k in ('parent','candidate'):
        folder=OUT/('autonomous-'+k)
        summaries[k]=read(folder/'summary.json')
        rows=[json.loads(l) for l in (folder/'results.jsonl').read_text(encoding='utf8').splitlines() if l]
        by_label[k]={r['id']:r for r in rows}
        assert len(by_label[k])==len(rows)
    ids=sorted(set(by_label['parent']) & set(by_label['candidate']))
    assert ids
    for ident in ids:
        a=by_label['parent'][ident];b=by_label['candidate'][ident]
        for field in ('initial_prompt_token_sha256','conditional_history_prompt_token_sha256'):
            assert a[field]==b[field]
    result={'scope':'Post-selection development probe with the same actor, decoding settings, mutation tasks and tests in both conditions.',
            'total_cases':37,'matched_cases':len(ids),'unmatched_or_pending':37-len(ids),'freeze_sha256':sha(OUT/'freeze.json'),
            'models':{}}
    for k in ('parent','candidate'):
        rows=[by_label[k][i] for i in ids]
        result['models'][k]={'attempted':len(by_label[k]),'supplied_history_all_tests':sum(x['same_actor_conditional']['all_provider_passed'] for x in rows),
                             'autonomous_all_tests':sum(x['all_provider_passed'] for x in rows),
                             'autonomous_declared_and_verified':sum(x['declared_complete_verified'] for x in rows),
                             'source_changed':sum(x['source_changed'] for x in rows),
                             'trace_summary_sha256':sha(OUT/('autonomous-'+k)/'summary.json')}
    (HERE/'same-tasks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    make()
    with (HERE/'RESULTS.md').open('a',encoding='utf8') as f:
        f.write('\n## Matched tool-history control\n\n')
        f.write(f"Both frozen models were scored on the same {len(ids)} mutation tasks. Within each model, the same batch-one actor received either the user request alone or the recorded read and failing-test history. Hidden provider assertions were used only for grading. This diagnostic was added after selection.\n\n")
        f.write('| All provider checks pass | Parent | Candidate |\n|---|---:|---:|\n')
        for title,field in [('Read and failing test supplied','supplied_history_all_tests'),('Model gathers evidence','autonomous_all_tests'),('Model also verifies and declares completion','autonomous_declared_and_verified')]:
            f.write(f"| {title} | {result['models']['parent'][field]}/{len(ids)} | {result['models']['candidate'][field]}/{len(ids)} |\n")
        if len(ids)<37:f.write(f"\nOnly {len(ids)} of the 37 tasks have paired results under the time ceiling.\n")
    print(json.dumps(result))
if __name__=='__main__':main()
