"""CPU-only source-change fixture: original approved demo sources stay immutable."""
import shutil
from common import H,KNOWLEDGE,rows,read,write,sha,memory_module


def main():
    out=H/'source-change-fixture';out.mkdir(exist_ok=False)
    original=KNOWLEDGE/'demo/demo-alpha';copy=out/'demo-alpha';copy.mkdir()
    for name in ('catalog.json','settings.json','python-notes.json'):shutil.copyfile(original/name,copy/name)
    old=next(r for r in rows(H/'prepared-v2/facts.jsonl')if r['scope']=='demo-alpha'and r['question']=='What is the configured worker count?')
    with memory_module().PersistentReferenceLibrary(out/'memory.sqlite',copy/'catalog.json','demo-alpha')as lib:
        before=lib.validate_record(old);assert before['valid']
        old_receipt=lib.lookup({'query':old['question']});assert old_receipt['knowledge']['answer']=='3'
        settings=read(copy/'settings.json');settings['worker_count']=13;write(copy/'settings.json',settings)
        after=lib.validate_record(old);assert not after['valid']
        current=lib.lookup({'query':old['question']});assert current['ok']and current['knowledge']['answer']=='13'
        assert current['knowledge']['source_sha256']!=old['source_sha256']
        result={'fixture_only':True,'model_run':False,'original_source_unchanged':sha(original/'settings.json')==old['source_sha256'],
                'before':before,'stale_record_after_source_change':after,'before_actual_receipt':old_receipt,'current_actual_receipt':current,
                'claim':'Actual persistent-memory validator rejected the stale export; lookup discovered changed fixture value. This is a CPU harness test, not model adaptation.'}
    write(out/'RESULT.json',result);print({'source_change_fixture':'PASS','old_answer':'3','new_answer':'13','stale_export_rejected':not after['valid']})


if __name__=='__main__':main()
