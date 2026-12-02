"""Combine frozen shard sets with a reproducible sample of foundation-code replay."""
from runner import *
import copy,random,shutil,tempfile
sys.path.insert(0,str(REPO))
from orrery.data_pipeline import verify_manifest

if __name__=="__main__":
    general=ROOT/"data/foundation-03/release-004/shards"
    novel=Path(sys.argv[1]).resolve()
    target=ROOT/"data/wide-foundation-mix-03"
    if target.exists():raise FileExistsError(target)
    a,b=[read(p/"manifest.json") for p in (general,novel)]
    for key in ("dtype","vocab_size","tokenizer_json_sha256","special_token_ids","bos_token_id","eos_token_id"):
        assert a[key]==b[key],key
    assert a["complete"] and b["complete"]
    rr=random.Random(66431)
    old=list(a["shards"]["train_shards"]);rr.shuffle(old)
    desired=min(a["token_counts"]["train"],max(12_000_000,round(b["token_counts"]["train"]*.60)))
    replay=[];count=0
    for e in old:
        replay.append((general,e));count+=e["num_tokens"]
        if count>=desired:break
    uploads=replay+[(novel,e) for e in b["shards"]["train_shards"]]
    rr.shuffle(uploads)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out=Path(tmp)/"export";out.mkdir()
        val=out/"val.bin"
        with val.open("xb") as sink:
            for p,m in ((general,a),(novel,b)):
                f=p/m["shards"]["val"]["filename"]
                assert sha(f)==m["shards"]["val"]["sha256"]
                with f.open("rb") as src:shutil.copyfileobj(src,sink)
        valdocs=a["doc_counts"]["val_raw_docs"]+b["doc_counts"]["val_raw_docs"]
        train=[];cursor=valdocs;origins=[];tokens=0;nondocs=0
        for i,(base,e) in enumerate(uploads):
            src=base/e["filename"];dest=out/f"train_{i:03d}.bin"
            assert sha(src)==e["sha256"]
            os.link(src,dest)
            doc=e["raw_docs"]
            train.append({**e,"filename":dest.name,"doc_range":[cursor,cursor+doc]})
            origins.append({"source":str(src),"source_sha256":e["sha256"],"target":dest.name})
            cursor+=doc;tokens+=e["num_tokens"];nondocs+=e["nonempty_docs"]
        m=copy.deepcopy(a)
        m.update(dataset="orrery-foundation-03",config="pinned-program-pairs-and-licensed-code",dataset_revision=hashlib.sha256(json.dumps(origins,sort_keys=True).encode()).hexdigest(),
            doc_ranges={"tokenizer_skip":[0,0],"val":[0,valdocs],"train":[valdocs,cursor]},
            doc_counts={"tokenizer_skip":0,"val_raw_docs":valdocs,"val_nonempty_docs":a["doc_counts"]["val_nonempty_docs"]+b["doc_counts"]["val_nonempty_docs"],"train_raw_docs":cursor-valdocs,"train_nonempty_docs":nondocs},
            target_train_tokens=tokens,token_counts={"val":val.stat().st_size//2,"train":tokens},
            shards={"val":{"filename":val.name,"num_bytes":val.stat().st_size,"num_tokens":val.stat().st_size//2,"sha256":sha(val)},"train_shards":train},
            shuffle={"scope":"deterministic interleaving of immutable upstream train shards","seed":66431})
        write(out/"manifest.json",m)
        verified_manifest=verify_manifest(out,tokenizer_dir=r"C:\Users\Nathan\Desktop\astra_wt\data\tok32k_v1",use_cache=False)
        if verified_manifest["token_counts"]!=m["token_counts"]:
            raise ValueError("Combined manifest token totals did not verify")
        write(out/"input-sources.json",dict(general_manifest_sha256=sha(general/"manifest.json"),
            program_pairs_manifest_sha256=sha(novel/"manifest.json"),replayed_library_tokens=count,new_program_pair_tokens=b["token_counts"]["train"],source_shards=origins))
        out.rename(target)
    print(json.dumps(m["token_counts"]))
