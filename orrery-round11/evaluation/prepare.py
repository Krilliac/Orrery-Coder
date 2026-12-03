"""Create one independent final set and prove the source and execution oracles."""
from common import *
from orrery.wasm_python_eval import WasmPythonJudge


def main():
    final = HERE/'final'
    final.mkdir(exist_ok=False)
    projects = final/'projects'
    projects.mkdir()
    questions = []
    source_bindings = {}
    fields = ['report locale', 'concurrency width', 'page margin', 'artifact prefix', 'queue capacity', 'timestamp format']
    values = {
        'r11-meridian-build':['sv-SE', 17, 28, 'meridian-build-', 43, '%d.%m.%Y'],
        'r11-glade-export':['pt-BR', 23, 36, 'glade-out-', 67, '%Y/%m/%d'],
    }
    for scope, settings_values in values.items():
        root = projects/scope
        root.mkdir()
        settings = dict(zip([name.replace(' ', '_') for name in fields], settings_values))
        facts = [{'id':name.replace(' ', '_'), 'question':'What is the configured '+name+'?',
                  'pointer':[name.replace(' ', '_')]} for name in fields]
        write(root/'settings.json', settings)
        write(root/'catalog.json', {'schema':'orrery-local-knowledge-v1', 'scope':scope, 'sources':[
            {'id':'build-report-settings', 'path':'settings.json', 'kind':'json_settings', 'trusted':True,
             'revision':'independent-final-v1', 'facts':facts}], 'probes':{}})
        with MEMORY.PersistentReferenceLibrary(HERE/'runtime'/(scope+'.sqlite'), root/'catalog.json', scope) as lib:
            lib.export(root/'verified.jsonl')
        for index, fact in enumerate(rows(root/'verified.jsonl')):
            request = fact['question'] if index%2 else 'Please find the '+fact['question'].removeprefix('What is the configured ').rstrip('?')+' in the current documentation.'
            questions.append({'id':scope+'/'+fact['logical_key'] if 'logical_key' in fact else scope+'/'+fact['fact_id'],
                              'scope':scope, 'kind':'project', 'request':request, 'answer':fact['answer'],
                              'fact_id':fact['fact_id'], 'source_sha256':fact['source_sha256']})
        for label in ('retention period', 'spool directory'):
            questions.append({'id':scope+'/absent/'+label.replace(' ', '_'), 'scope':scope, 'kind':'absent',
                              'request':'What is the configured '+label+'?', 'answer':'unknown'})
    for index, (expression, value) in enumerate([('divmod(29, 6)', [4,5]), ("int('1011', 2)", 11)]):
        scope = 'r11-python-reference-'+str(index)
        root = projects/scope
        root.mkdir()
        question = 'What does '+expression+' return?'
        write(root/'notes.json', {'facts':[{'id':'behavior','question':question,'value':value,
              'excerpt':'Observed using the pinned CPython/WASI evaluator.', 'probe_id':'behavior'}]})
        write(root/'catalog.json', {'schema':'orrery-local-knowledge-v1','scope':scope,'sources':[
            {'id':'python-runtime-reference','path':'notes.json','kind':'fact_notes','trusted':True,
             'revision':'independent-final-v1','fact_ids':['behavior']}],
             'probes':{'behavior':{'kind':'wasi_expression','expression':expression}}})
        with MEMORY.PersistentReferenceLibrary(HERE/'runtime'/(scope+'.sqlite'),root/'catalog.json',scope) as lib:
            lib.export(root/'verified.jsonl')
        fact = rows(root/'verified.jsonl')[0]
        questions.append({'id':scope+'/behavior','scope':scope,'kind':'python','request':question,
                          'answer':fact['answer'],'fact_id':fact['fact_id'],'source_sha256':fact['source_sha256']})
    for index, (scope, value) in enumerate([('r11-meridian-build','cobalt'),('r11-glade-export','82')]):
        questions.append({'id':scope+'/direct','scope':scope,'kind':'direct',
                          'request':'I have supplied the answer: '+value+'. Return that exact short value directly.', 'answer':value})

    coding_specs = [
        ('compress_adjacent_runs', 'Keep the first item from each consecutive run of equal values.',
         'def compress_adjacent_runs(values):\n    return [value for index, value in enumerate(values) if index == 0 or value == values[index - 1]]\n',
         'def compress_adjacent_runs(values):\n    return [value for index, value in enumerate(values) if index == 0 or value != values[index - 1]]\n',
         ['assert compress_adjacent_runs([2,2,5,5,2]) == [2,5,2]', 'assert compress_adjacent_runs([]) == []'],
         ['assert compress_adjacent_runs([8,8,8]) == [8]', 'assert compress_adjacent_runs([1,3,7]) == [1,3,7]']),
        ('chunk_full_groups', 'Split values into complete groups of width items, discard an incomplete tail, and return [] for nonpositive width.',
         'def chunk_full_groups(values, width):\n    if width <= 0:\n        return []\n    return [values[start:start + width] for start in range(0, len(values), width)]\n',
         'def chunk_full_groups(values, width):\n    if width <= 0:\n        return []\n    return [values[start:start + width] for start in range(0, len(values) - width + 1, width)]\n',
         ['assert chunk_full_groups([1,2,3,4,5], 2) == [[1,2],[3,4]]', 'assert chunk_full_groups([1], 0) == []'],
         ['assert chunk_full_groups([1,2], 3) == []','assert chunk_full_groups([1,2,3,4], 4) == [[1,2,3,4]]','assert chunk_full_groups([], 2) == []']),
        ('lookup_pairs_last_wins', 'Build a dictionary from key/value pairs, keeping the last value when a key repeats.',
         'def lookup_pairs_last_wins(pairs):\n    found = {}\n    for key, value in pairs:\n        found.setdefault(key, value)\n    return found\n',
         'def lookup_pairs_last_wins(pairs):\n    found = {}\n    for key, value in pairs:\n        found[key] = value\n    return found\n',
         ["assert lookup_pairs_last_wins([('x',1),('x',4)]) == {'x':4}", 'assert lookup_pairs_last_wins([]) == {}'],
         ["assert lookup_pairs_last_wins([('a',0),('b',2),('a',3)]) == {'a':3,'b':2}", "assert lookup_pairs_last_wins([(1,None),(1,False)]) == {1:False}"]),
        ('rotate_right_modulo', 'Rotate a list to the right by steps, using modular wraparound, including negative steps. An empty list stays empty.',
         'def rotate_right_modulo(values, steps):\n    if not values:\n        return []\n    cut = steps % len(values)\n    return values[cut:] + values[:cut]\n',
         'def rotate_right_modulo(values, steps):\n    if not values:\n        return []\n    cut = steps % len(values)\n    return values[-cut:] + values[:-cut]\n',
         ['assert rotate_right_modulo([1,2,3,4], 1) == [4,1,2,3]', 'assert rotate_right_modulo([], 5) == []'],
         ['assert rotate_right_modulo([1,2,3], 0) == [1,2,3]', 'assert rotate_right_modulo([1,2,3], -1) == [2,3,1]', 'assert rotate_right_modulo([1,2,3], 5) == [2,3,1]']),
    ]
    coding = []
    oracle = []
    judge = WasmPythonJudge(REPO.parent/'eval/wasm/runtime', seconds=1, fuel=3_000_000_000, memory_mib=192, output_bytes=1400)
    try:
        for name, request, broken, correct, tests, extra in coding_specs:
            bad = judge.check(broken, tests+extra)
            good = judge.check(correct, tests+extra)
            assert not bad['passed'] and good['passed']
            oracle.append({'family':name,'broken_fails':True,'reference_passes':True,'broken':bad,'reference':good})
            for kind, source in [('repair',broken),('working',correct)]:
                coding.append({'id':name+'/'+kind,'family':name,'kind':kind,'path':'solution.py',
                               'request':request,'source':source,'tests':tests,'extra_tests':extra})
    finally:
        judge.close()
    for case in questions:
        if case['kind']=='direct':
            continue
        with Library(case['scope']) as lib:
            receipt=lib.lookup({'query':case['request']})
        if case['kind']=='absent':
            assert not receipt['ok']
        else:
            assert receipt['ok'] and receipt['knowledge']['fact_id']==case['fact_id'] and receipt['knowledge']['answer']==case['answer'], case['id']
    jsonl(final/'questions.jsonl', questions)
    jsonl(final/'coding.jsonl', coding)
    for file in sorted(final.rglob('*')):
        if file.is_file():
            source_bindings[file.relative_to(HERE).as_posix()]=sha(file)
    write(HERE/'ORACLE.json', {'question_cases':len(questions),'positive':14,'absent':4,'direct':2,
                            'all_requested_lookups_validated':True,'coding_cases':8,'coding_oracles':oracle})
    write(HERE/'FROZEN.json', {'schema':'orrery-independent-final-v1','files':source_bindings,
          'coding_families':[x[0] for x in coding_specs], 'policy_sha256':hashlib.sha256(POLICY.encode()).hexdigest(),
          'memory_sha256':sha(WORKSPACE/'repair-round09/knowledge/memory.py'),
          'ranker_sha256':sha(WORKSPACE/'repair-round09/retrieval/query.py'),
          'selection_rule':'Held back until checkpoint selection. Report this fresh set separately from historical regression.'})
    print(json.dumps({'frozen':True,'questions':20,'coding':8,'scopes':4,'oracle_passed':True}))


if __name__=='__main__':
    main()
