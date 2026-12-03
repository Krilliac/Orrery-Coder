"""Conservative host lexical projection onto current approved scope-local facts."""
from collections import Counter
from datetime import datetime,timezone
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

HERE=Path(__file__).resolve().parent
MEMORY=HERE.parent/'knowledge/memory.py'
ORRERY=Path('D:/CodexScratch/orrery-coder-20261201/worktree')
WASM=ORRERY.parent/'eval/wasm/runtime-env/Lib/site-packages'
RULE_VERSION='scoped-lexical-projection-v3'
STOP=frozenset('a an the is are was were be been being what which who where when how do does did return returns result results value values give gives get gets come comes from of to in on at by with for and or as this that these those it its i me my we our you your please can could would should tell show find check look lookup up about according say says use using current currently configured configuration approved verified documented documentation reference references source sources backed notes note project scope need want answer answers'.split())
NEGATION=frozenset('not never except excluding without instead different changed reverse reversed descending neither nor'.split())
MIN_RECORD_COVERAGE=.75
MIN_QUERY_COVERAGE=.65
MIN_SCORE=.80
MIN_MARGIN=.18
MAX_RECORDS=512


def digest(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def words(text):
    # Query/source length is bounded; this linear character scanner avoids
    # regex backtracking and deliberately performs no code execution.
    normalized=unicodedata.normalize('NFKC',text).casefold();parts=[];current=[]
    for character in normalized:
        if character.isalnum()or character=='_':current.append(character)
        elif current:parts.append(''.join(current));current=[]
    if current:parts.append(''.join(current))
    expanded=[]
    for part in parts:expanded.extend(piece for piece in part.split('_')if piece)
    return expanded


def stem(word):
    if len(word)>4 and word.endswith('ies'):return word[:-3]+'y'
    if len(word)>4 and word.endswith('s')and not word.endswith(('ss','us','is')):return word[:-1]
    return word


def terms(text):return {stem(word)for word in words(text)if word not in STOP}


def literal_signature(text):
    # Preserve numeric order, quoted string contents, and code delimiters.
    # Changed expressions must not inherit an approved answer through bag-of-
    # words similarity. Cosmetic whitespace/prose punctuation is ignored.
    numbers=re.findall(r'(?<!\w)\d+(?:\.\d+)?',text)
    quoted=re.findall(r"'([^'\n]*)'|\"([^\"\n]*)\"",text)
    strings=[left if left else right for left,right in quoted]
    operators=''.join(c for c in text if c in '[]{}()=+-*/%<>|&^~')
    islands=[];covered=-1
    for candidate in re.finditer(r'[A-Za-z_][A-Za-z0-9_]*\s*\(|[\"\x27{\[]',text):
        start=candidate.start()
        if start<covered:continue
        found=False
        for end in range(len(text),candidate.end()-1,-1):
            expression=text[start:end].strip()
            try:tree=ast.parse(expression,mode='eval')
            except (SyntaxError,ValueError,RecursionError):continue
            islands.append(ast.dump(tree,include_attributes=False));covered=end;found=True;break
        if not found:return None
    return numbers,strings,operators,islands


def rank(question,records):
    query_terms=terms(question)
    query_signature=literal_signature(question)
    if query_signature is None:return None,{'reason':'unsupported_code_signature'}
    if not query_terms:return None,{'reason':'no_distinctive_terms'}
    if set(words(question))&NEGATION:return None,{'reason':'unsupported_negation_or_transformation'}
    indexed=[terms(row['question'])for row in records]
    counts=Counter(term for item in indexed for term in item);count=len(indexed)
    weights={term:math.log((count+1)/(frequency+1))+1 for term,frequency in counts.items()}
    unknown_weight=max(weights.values(),default=1.0)
    query_total=sum(weights.get(term,unknown_weight)for term in query_terms)
    ranked=[]
    for row,record_terms in zip(records,indexed):
        if not record_terms or query_signature!=literal_signature(row['question']):continue
        # Unknown informative words may express transformations or additional
        # constraints. Favor abstention instead of filling their meaning in.
        if query_terms-record_terms:continue
        common=query_terms&record_terms
        overlap=sum(weights[term]for term in common)
        record_coverage=overlap/sum(weights[term]for term in record_terms)
        query_coverage=overlap/query_total
        score=.55*record_coverage+.45*query_coverage
        ranked.append((score,row['fact_id'],row,record_coverage,query_coverage))
    ranked.sort(key=lambda row:(-row[0],row[1]))
    diagnostics={'rule_version':RULE_VERSION,'candidates':[{'fact_id':item[1],'score':item[0],'record_coverage':item[3],'query_coverage':item[4]}for item in ranked[:3]]}
    if not ranked:return None,{**diagnostics,'reason':'no_literal_compatible_candidate'}
    best=ranked[0];runner=ranked[1][0]if len(ranked)>1 else 0.0;margin=best[0]-runner
    diagnostics['margin']=margin
    if best[3]<MIN_RECORD_COVERAGE or best[4]<MIN_QUERY_COVERAGE or best[0]<MIN_SCORE:return None,{**diagnostics,'reason':'insufficient_overlap'}
    if margin<MIN_MARGIN:return None,{**diagnostics,'reason':'ambiguous_margin'}
    return best[2],{**diagnostics,'reason':'unique_supported_projection'}


def memory_class():
    os.environ.setdefault('PROCESSOR_ARCHITECTURE','AMD64');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
    sys.dont_write_bytecode=True;sys.path.insert(0,str(ORRERY));sys.path.append(str(WASM))
    specification=importlib.util.spec_from_file_location('approved_scope_memory',MEMORY);module=importlib.util.module_from_spec(specification);specification.loader.exec_module(module)
    return module.PersistentReferenceLibrary


def abstain(reason,metadata):
    return {'tool':'docs','ok':False,'status':'retrieval_abstained','returncode':1,'stdout':'','stderr':reason,'changes':[],'truncated':False,
            'verified_answer':None,'answer_origin':'host_retrieval_abstention','model_generated':False,'retrieval':metadata}


def query(question,*,db_path,catalog_path,scope):
    """Return a real canonical docs receipt + verbatim answer, or explicit abstention.

    The question is not retained or used for training. Caller owns/authorizes the
    explicit catalog, scope and audit-DB path. No network, model or GPU is used.
    """
    metadata={'rule_version':RULE_VERSION,'host_retrieval':True,'model_generated':False,'raw_query_stored':False,
              'weight_update_performed':False,'scope':scope,'rule_code_sha256':digest(__file__),'memory_core_sha256':digest(MEMORY)}
    if not isinstance(question,str)or not 1<=len(question)<=300:return abstain('Provide a query of1..300characters.',metadata)
    library_type=memory_class()
    try:
        with library_type(db_path,catalog_path,scope)as lib:
            # The authoritative export forces source reconciliation and behavior
            # probes. Temporary exports contain approved facts, never raw queries.
            with tempfile.TemporaryDirectory(dir=HERE,prefix='current-export-')as temporary:
                export=Path(temporary)/'facts.jsonl';lib.export(export)
                records=[]
                with export.open(encoding='utf8')as stream:
                    for line in stream:
                        if len(line)>65536:return abstain('Export row exceeds bounded size.',metadata)
                        row=json.loads(line)
                        if len(records)>=MAX_RECORDS:return abstain('Scope exceeds bounded retrieval record count.',metadata)
                        validation=lib.validate_record(row)
                        if row.get('scope')==scope and row.get('approved')is True and validation.get('valid')and validation.get('approved'):records.append(row)
            selected,diagnostics=rank(question,records);metadata.update(diagnostics,validated_records=len(records),validated_at=datetime.now(timezone.utc).isoformat())
            if selected is None:return abstain(diagnostics['reason'],metadata)
            # Search projection is a host action. The underlying source lookup
            # still returns its own actual receipt; no answer is synthesized.
            valid=lib.validate_record(selected)
            if not valid.get('valid'):return abstain('Selected source became stale.',metadata)
            receipt=lib.lookup({'query':selected['question']})
            knowledge=receipt.get('knowledge',{})
            if not receipt.get('ok')or knowledge.get('fact_id')!=selected['fact_id']or knowledge.get('source_sha256')!=selected['source_sha256']or knowledge.get('evidence_digest')!=selected['evidence_digest']:
                return abstain('Canonical lookup did not uniquely reproduce the current selected fact.',{**metadata,'canonical_receipt':receipt})
            if not lib.validate_record(selected).get('valid'):return abstain('Source changed during retrieval.',metadata)
            metadata.update(canonical_query=selected['question'],canonical_projection_origin='host_lexical_ranker',fact_id=selected['fact_id'])
            return {**receipt,'verified_answer':selected['answer'],'answer_origin':'host_retrieved_verified_record','model_generated':False,
                    'source':{'scope':scope,'id':selected['source_id'],'revision':selected['source_revision'],'sha256':selected['source_sha256'],'evidence_digest':selected['evidence_digest']},'retrieval':metadata}
    except (OSError,ValueError,KeyError,TypeError)as error:return abstain('Source validation failed: '+type(error).__name__,metadata)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--catalog',type=Path,required=True);parser.add_argument('--scope',required=True);parser.add_argument('--question',required=True);parser.add_argument('--db',type=Path)
    args=parser.parse_args();database=args.db or HERE/'runtime'/((hashlib.sha256(str(args.catalog.resolve()).encode()+args.scope.encode()).hexdigest())+'.sqlite')
    print(json.dumps(query(args.question,db_path=database,catalog_path=args.catalog,scope=args.scope),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
