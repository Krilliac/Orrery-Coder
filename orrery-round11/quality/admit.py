"""Immutable admitted view with conservative pair-mapping exclusions and metadata audit."""
from common import *
import ast
import shutil
from collections import Counter


def exclusion(case):
    text=(case['request']+' '+case['source']+' '+case['reference']).casefold()
    if any(fragment in text for fragment in('last_wins','last_occurrence','last-occurrence')):return 'reserved_last_wins_alias'
    tree=ast.parse(case['reference'])
    if any(isinstance(node,ast.DictComp)for node in ast.walk(tree)):return 'conservative_dict_comprehension'
    if any(isinstance(node,ast.Call)and isinstance(node.func,ast.Name)and node.func.id=='dict'and node.args for node in ast.walk(tree)):return 'conservative_dict_from_iterable'
    dict_names={target.id for node in ast.walk(tree)if isinstance(node,ast.Assign)and(isinstance(node.value,ast.Dict)or isinstance(node.value,ast.Call)and isinstance(node.value.func,ast.Name)and node.value.func.id in('dict','defaultdict'))for target in node.targets if isinstance(target,ast.Name)}
    for loop in [node for node in ast.walk(tree)if isinstance(node,(ast.For,ast.AsyncFor))]:
        from_mapping=isinstance(loop.iter,ast.Call)and isinstance(loop.iter.func,ast.Attribute)and loop.iter.func.attr=='items'
        if from_mapping:continue
        for node in ast.walk(loop):
            targets=node.targets if isinstance(node,ast.Assign)else[node.target]if isinstance(node,(ast.AnnAssign,ast.AugAssign))else[]
            if any(isinstance(target,ast.Subscript)and isinstance(target.value,ast.Name)and target.value.id in dict_names for target in targets):return 'conservative_mapping_assignment_from_sequence'
    if any(word in text for word in('pair','tuple'))and any(word in text for word in('mapping','dictionary')):return 'conservative_pair_mapping_description'
    return None


def main():
    source=H/'data';out=H/'admitted';out.mkdir(exist_ok=False);manifest=read(source/'manifest.json')
    cases=rows(source/'code-train-cases.jsonl');dev=rows(source/'code-dev.jsonl');removed={};accepted=[]
    for case in cases:
        reason=exclusion(case)
        if reason:removed[case['id']]=reason
        else:accepted.append(case)
    admitted_dev=[case for case in dev if not exclusion(case)]
    train=[row for row in rows(source/'train.jsonl')if row['id']not in removed]
    for name in('qa-dev.jsonl','facts.jsonl'):shutil.copyfile(source/name,out/name)
    jsonl(out/'train.jsonl',train);jsonl(out/'code-dev.jsonl',admitted_dev);jsonl(out/'code-train-cases.jsonl',accepted)
    metadata={}
    for split,values in [('train',accepted),('selection_dev',admitted_dev)]:
        metadata[split]=[{'id':case['id'],'family':case['family'],'source_identity':case['source_identity'],'function_names':[n.name for n in ast.walk(ast.parse(case['reference']))if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))],'fault_kind':case['fault_kind'],'pair_mapping_screen_passed':True}for case in values]
    write(out/'FAMILY-METADATA.json',metadata)
    manifest.update(admitted=True,preliminary_manifest_sha256=sha(source/'manifest.json'),train_rows=len(train),stages=dict(Counter(row['stage']for row in train)),genuine_source_functions=len({case['source_identity']for case in accepted}),removed_pairs_mapping=removed,
      code_dev_cases=len(admitted_dev),pair_mapping_exclusion='Aliases+DictComp+dict(iterable)+non-items-loop writes into initialized dictionaries+pair/tuple mapping descriptions',files={p.name:sha(p)for p in out.glob('*.jsonl')})
    write(out/'manifest.json',manifest)
    print({'train_rows':len(train),'code_rows':len(accepted),'code_dev':len(admitted_dev),'removed':dict(Counter(removed.values())),'manifest_sha256':sha(out/'manifest.json'),'train_sha256':sha(out/'train.jsonl'),'family_metadata_sha256':sha(out/'FAMILY-METADATA.json')},flush=True)


if __name__=='__main__':main()
