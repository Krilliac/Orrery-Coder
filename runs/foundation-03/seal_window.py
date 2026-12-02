"""Record the actual time-bound training run after its scheduled cutoff."""
from datetime import datetime, timezone
from pathlib import Path
import json
from runner import D, ROOT, END, read, sha
from report03 import main as report

def events(path):
    with path.open(encoding='utf8') as source:
        return [json.loads(line) for line in source if line.strip()]

def main():
    now=datetime.now(timezone.utc)
    if now < END:
        raise ValueError('Training window has not ended.')
    audit=read(D/'deadline-process-audit.json')
    forward=read(D/'forward.json')
    review=read(D/'reviewed-decision.json')
    record={'window_start_utc':'2026-12-01T23:04:25Z','window_end_utc':END.isoformat(),
            'scheduled_hours':3,'audit':audit,'sealed_utc':now.isoformat(),'training_runs':{},
            'forward':forward,'default':review['selected_label'],'reviewed_decision_sha256':sha(D/'reviewed-decision.json')}
    for run in ('bridge','small-cpt-clean','wide-cpt','small-sft','wide-sft','stock3b-adaptation'):
        log=D/run/'metrics.jsonl'
        rows=events(log)
        training=next(r for r in reversed(rows) if r['event']=='train')
        last=rows[-1]
        assert last['event'] in {'complete','run_end','clock_snapshot'}
        record['training_runs'][run]={'updates':last['step'],'metrics_sha256':sha(log),
                                      'input_tokens':last.get('tokens',training.get('segment_input_tokens')),
                                      'supervised_tokens':training.get('segment_supervised_tokens')}
    if forward['status']=='trained':
        log=Path(forward['run'])/'metrics.jsonl'
        last=events(log)[-1]
        end=datetime.fromisoformat(last['time_utc'])
        assert last['event']=='run_end' and end<=END
        record['forward_end_utc']=end.isoformat()
        record['forward_metrics_sha256']=sha(log)
    target=D/'COMPLETE.json'
    if not target.exists():
        target.write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    report()
    for name in ('RESULTS.md','CONTINUATION-02.md'):
        path=ROOT/name
        data=path.read_text(encoding='utf8')
        link='[Subsequent three-hour training and held-out results](FOUNDATION-03.md)'
        if link not in data:
            with path.open('a',encoding='utf8') as f:
                f.write('\n'+link+'\n')
    print('TRAINING_WINDOW_SEALED',target)

if __name__=='__main__':main()
