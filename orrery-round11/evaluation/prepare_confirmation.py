"""Freeze a second unopened confirmation set for a later optimization decision."""
from common import *
import shutil
from orrery.wasm_python_eval import WasmPythonJudge


def main():
    target=HERE/'confirmation'
    target.mkdir(exist_ok=False)
    final=target/'final'
    projects=final/'projects'
    projects.mkdir(parents=True)
    questions=[]
    fields=['manifest compression','metric interval','column ordering']
    settings={
        'r11-confirm-harbor-index':['lz4',41,'lexical'],
        'r11-confirm-cedar-metrics':['zstd',73,'insertion'],
    }
    for scope,values in settings.items():
        root=projects/scope
        root.mkdir()
        facts=[{'id':name.replace(' ','_'),'question':'What is the configured '+name+'?',
                'pointer':[name.replace(' ','_')]}for name in fields]
        write(root/'settings.json',dict(zip([f['id']for f in facts],values)))
        write(root/'catalog.json',{'schema':'orrery-local-knowledge-v1','scope':scope,'sources':[
            {'id':'export-observability-settings','path':'settings.json','kind':'json_settings','trusted':True,
             'revision':'independent-confirmation-v1','facts':facts}], 'probes':{}})
        with MEMORY.PersistentReferenceLibrary(target/'runtime'/(scope+'.sqlite'),root/'catalog.json',scope)as lib:
            lib.export(root/'verified.jsonl')
            records=rows(root/'verified.jsonl')
            for fact in records:
                request=fact['question']
                selected,_=RANKER.rank(request,records)
                assert selected and selected['fact_id']==fact['fact_id']
                receipt=lib.lookup({'query':selected['question']})
                assert receipt['ok'] and receipt['knowledge']['answer']==fact['answer']
                questions.append({'id':scope+'/'+fact['fact_id'],'scope':scope,'kind':'project','request':request,
                                  'answer':fact['answer'],'fact_id':fact['fact_id'],'source_sha256':fact['source_sha256']})
            missing='What is the configured snapshot cadence?'
            assert RANKER.rank(missing,records)[0]is None
            questions.append({'id':scope+'/absent','scope':scope,'kind':'absent','request':missing,'answer':'unknown'})

    definitions=[
        ('interleave_strings_with_tail','Interleave characters from left and right, starting with left. Append every remaining character of the longer string.',
         'def interleave_strings_with_tail(left, right):\n    return "".join(a + b for a, b in zip(left, right))\n',
         'def interleave_strings_with_tail(left, right):\n    paired = min(len(left), len(right))\n    return "".join(a + b for a, b in zip(left, right)) + left[paired:] + right[paired:]\n',
         ["assert interleave_strings_with_tail('abc','12') == 'a1b2c'", "assert interleave_strings_with_tail('','xy') == 'xy'"],
         ["assert interleave_strings_with_tail('q','789') == 'q789'", "assert interleave_strings_with_tail('ab','XY') == 'aXbY'", "assert interleave_strings_with_tail('','') == ''"]),
        ('transpose_rectangular_rows','Transpose a rectangular nested list. Rows become columns. The input is rectangular, and an empty input returns an empty list.',
         'def transpose_rectangular_rows(rows):\n    return [list(row) for row in rows]\n',
         'def transpose_rectangular_rows(rows):\n    return [list(column) for column in zip(*rows)]\n',
         ['assert transpose_rectangular_rows([[1,2,3],[4,5,6]]) == [[1,4],[2,5],[3,6]]', 'assert transpose_rectangular_rows([]) == []'],
         ['assert transpose_rectangular_rows([[7],[8],[9]]) == [[7,8,9]]', 'assert transpose_rectangular_rows([[2,3]]) == [[2],[3]]', 'assert transpose_rectangular_rows([[],[]]) == []']),
    ]
    cases=[]
    oracles=[]
    judge=WasmPythonJudge(REPO.parent/'eval/wasm/runtime',seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1400)
    try:
        for name,request,broken,reference,tests,hidden in definitions:
            bad=judge.check(broken,tests+hidden)
            good=judge.check(reference,tests+hidden)
            assert not bad['passed']and good['passed']
            oracles.append({'family':name,'broken_fails':True,'reference_passes':True,'broken':bad,'reference':good})
            for kind,source in [('repair',broken),('working',reference)]:
                cases.append({'id':name+'/'+kind,'family':name,'kind':kind,'path':'solution.py','request':request,
                              'source':source,'tests':tests,'extra_tests':hidden})
    finally:
        judge.close()
    jsonl(final/'questions.jsonl',questions)
    jsonl(final/'coding.jsonl',cases)
    # Keep the scoring implementation independent of future changes to the primary evaluator.
    common_source=(HERE/'common.py').read_text(encoding='utf8')
    assert 'WORKSPACE = HERE.parents[1]'in common_source
    (target/'common.py').write_text(common_source.replace('WORKSPACE = HERE.parents[1]','WORKSPACE = HERE.parents[2]',1),encoding='utf8')
    evaluate_source=(HERE/'evaluate.py').read_text(encoding='utf8')
    for old,new in [("'absent_cases':4","'absent_cases':2"),("'direct_cases':2","'direct_cases':0"),
                    ("'repairs':4","'repairs':2"),("'working_cases':4","'working_cases':2")]:
        assert old in evaluate_source
        evaluate_source=evaluate_source.replace(old,new)
    (target/'evaluate.py').write_text(evaluate_source,encoding='utf8')
    shutil.copyfile(HERE/'audit.py',target/'audit.py')
    files={p.relative_to(target).as_posix():sha(p)for p in final.rglob('*')if p.is_file()}
    write(target/'ORACLE.json',{'qa_cases':8,'facts':6,'missing':2,'direct':0,'coding':4,
                               'question_oracle_passed':True,'coding_oracles':oracles})
    write(target/'FROZEN.json',{'schema':'orrery-independent-confirmation-v1','files':files,
        'coding_families':[d[0]for d in definitions],'policy_sha256':hashlib.sha256(POLICY.encode()).hexdigest(),
        'memory_sha256':sha(WORKSPACE/'repair-round09/knowledge/memory.py'),
        'ranker_sha256':sha(WORKSPACE/'repair-round09/retrieval/query.py'),
        'intended_use':'One unopened confirmation after any separately selected second optimization. No model has been scored on it.'})
    write(target/'EVALUATOR-SEAL.json',{'files':{name:sha(target/name)for name in ('common.py','evaluate.py','audit.py')},
        'primary_evaluator_sha256':sha(HERE/'evaluate.py'),'scoring_changes':'Fixture relocation and denominator counts only.'})
    print(json.dumps({'confirmation_frozen':True,'qa':8,'coding':4,'models_evaluated':0,
                      'data_sha256':sha(target/'FROZEN.json')}))


if __name__=='__main__':
    main()
