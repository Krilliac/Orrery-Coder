"""Record a post-selection audit of attempted edit destinations and the filename control."""
from collections import Counter
from pathlib import Path
import json
import shutil
from round import HERE,OUT,read
from publish import LOCAL,REPO,BRANCH,SUB,git,gh

def main():
    results={}
    for label in ('parent','candidate'):
        folder=OUT/('confirmation-'+label);summary=read(folder/'summary.json')
        count=Counter()
        for row in summary['results']:
            v=read(folder/(row['id']+'.json'))
            for ev in v['episode']['events']:
                a=ev.get('action',{});o=ev.get('observation',{})
                if a.get('tool')!='edit':continue
                count['attempted']+=1
                if a['args'].get('path')=='solution.py':count['requested_solution_py']+=1
                if o.get('stderr')=='file is not declared for this session':count['undeclared']+=1
                if o.get('ok'):count['accepted']+=1
        results[label]=dict(count)
    note=['','## Filename diagnosis','',
          'After checkpoint selection, the candidate requested nine edits across the ten fresh workspaces. Every edit targeted the undeclared filename `solution.py`, and the runtime rejected all nine. That filename is shared by the 400 mutation trajectories. The parent proposed zero edits on this suite.']
    assert results['candidate']=={'attempted':9,'requested_solution_py':9,'undeclared':9}
    assert results['parent'].get('attempted',0)==0
    diagnostic={'timing':'post-selection','confirmation':results}
    path=HERE/'filename-control-summary.json'
    if path.is_file():
        control=read(path);diagnostic['renamed_control']=control
        note+=['',control['report_text']]
    text=(HERE/'RESULTS.md').read_text(encoding='utf8')
    if '## Filename diagnosis' in text:raise ValueError('Analysis already added')
    text=text.rstrip()+'\n'+'\n'.join(note)+'\n';(HERE/'RESULTS.md').write_text(text,encoding='utf8')
    prev=read(HERE/'published.json')
    if git('rev-parse','HEAD')!=prev['commit'] or git('status','--porcelain'):raise ValueError('Experiment checkout changed')
    if json.loads(gh('repos/'+REPO))['private'] is not True:raise ValueError('Destination no longer private')
    target=LOCAL/SUB;shutil.copyfile(HERE/'RESULTS.md',target/'RESULTS.md')
    file=target/'SCORES.json';metrics=read(file);metrics['filename_diagnosis']=diagnostic;file.write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf8')
    git('add','--',SUB+'/RESULTS.md',SUB+'/SCORES.json')
    assert set(git('diff','--cached','--name-only').splitlines())=={SUB+'/RESULTS.md',SUB+'/SCORES.json'}
    git('diff','--cached','--check');git('commit','-m','Measure dependence on the repair filename')
    oid=git('rev-parse','HEAD');git('push','origin',oid+':refs/heads/'+BRANCH)
    assert git('ls-remote','--heads','origin','refs/heads/'+BRANCH).split()[0]==oid
    assert gh('repos/'+REPO+'/git/ref/heads/main','--jq','.object.sha')==prev['main']
    (HERE/'published.json').write_text(json.dumps({**prev,'commit':oid},indent=2)+'\n',encoding='utf8')
    print('PUBLISHED',oid)
if __name__=='__main__':main()
