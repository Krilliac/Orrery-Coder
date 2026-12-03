"""Final read-only integrity/screen/split audit of the three frozen training inputs."""
from pathlib import Path
from collections import Counter
import hashlib
import json

H=Path(__file__).resolve().parent
SOURCE=Path('D:/CodexScratch/orrery-coder-20261201/data/instruct-03')


def sha(p):
    with p.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(p):return json.loads(p.read_text(encoding='utf8'))


def rows(p):
    with p.open('rb')as stream:
        for line in stream:
            if line.strip():yield json.loads(line),line


def main():
    screen=read(H/'SOURCE_SCREEN.json');blocked={r['source_identity']for r in screen['removed']};original={};source_sets={}
    for split in ('train','dev'):
        source_sets[split]=set()
        for row,raw in rows(SOURCE/(split+'.jsonl')):
            identity=row['source']['row_id'];source_sets[split].add(identity)
            original[identity]=hashlib.sha256(raw.rstrip(b'\r\n')).hexdigest()
    sets={};family_sets={};counts={};files={};record_payloads=0
    for tag in ('broad-screened','v1-safe','v2'):
        folder=H/tag;manifest=read(folder/'manifest.json')
        for name,value in manifest['files'].items():assert sha(folder/name)==value,(tag,name)
        if tag!='broad-screened':assert read(folder/'AUDIT.json')['passed']
        sets[tag]={};family_sets[tag]={};counts[tag]={};files[tag]={}
        for split in ('train','dev'):
            identities=set();groups=set();n=0
            for row,raw in rows(folder/(split+'.jsonl')):
                identity=row['source']['row_id']if tag=='broad-screened'else row['source_identity']
                assert identity not in blocked and identity in source_sets[split]
                identities.add(identity);n+=1
                if tag=='broad-screened':
                    assert hashlib.sha256(raw.rstrip(b'\r\n')).hexdigest()==original[identity]
                    record_payloads+=1;groups.add(row['source']['group_id'])
                else:groups.add(row['family'])
            assert n==manifest['rows'][split]
            sets[tag][split]=identities;family_sets[tag][split]=groups;counts[tag][split]=n
            files[tag][split]=sha(folder/(split+'.jsonl'))
        assert sets[tag]['train'].isdisjoint(sets[tag]['dev'])and family_sets[tag]['train'].isdisjoint(family_sets[tag]['dev'])
    for split in ('train','dev'):
        assert sets['v1-safe'][split].isdisjoint(sets['v2'][split])
        assert family_sets['v1-safe'][split].isdisjoint(family_sets['v2'][split])
        for tag in ('v1-safe','v2'):assert sets[tag][split].issubset(sets['broad-screened'][split])
    all_train=sets['v1-safe']['train']|sets['v2']['train'];all_dev=sets['v1-safe']['dev']|sets['v2']['dev']
    assert all_train.isdisjoint(all_dev)
    report={'passed':True,'inputs':counts,'sha256':files,'consolidated_screen_sha256':sha(H/'SOURCE_SCREEN.json'),'reserved_source_ids_absent':True,'original_source_split_preserved':True,'repair_additions_identity_and_ast_disjoint':True,'repair_functions':{'train':len(all_train),'dev':len(all_dev)},'raw_json_record_payloads_byte_identical':record_payloads,'raw_record_delimiter_clarification':'Original JSONL uses CRLF and derived JSONL uses LF. JSON record payload bytes, Python code strings, question text and metadata are identical; only outer record separators normalized. Historical byte-identical-row wording refers to payloads, not original CRLF delimiters.','verification_scope':'v1-safe is a byte-identical subset of the independently fully replayed v1; v2 independently fully replayed all retained labels. Broad synthesis inherits original checked provider-test receipts. No additional conceptual screen beyond frozen SOURCE_SCREEN.','no_gpu_or_node_or_external_transfer':True}
    (H/'FINAL_CHECKS.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
