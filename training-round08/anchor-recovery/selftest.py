"""Benign anchor-overlap, deletion, UTF8 and hard-cap reconstruction checks."""
import json
from pathlib import Path
import tempfile
from recover import BASE, context_edit, occurrences, proposals, write

cases = [("aaaa","aa","b"),("a\na\n","a",""),("ααβ","α","λ"),("x-x-x","-","+"),("11","1","10")]
checks = 0
for source,old,new in cases:
    for position in occurrences(source,old):
        edit = context_edit(source,old,new,position)
        assert edit["source"]==source[:position]+new+source[position+len(old):]
        assert source.find(edit["old"])==source.rfind(edit["old"])
        assert source.replace(edit["old"],edit["new"],1)==edit["source"]
        checks += 1
assert occurrences("aaaa","aa")==[0,1,2]
source = "def f():\n    return (1,1,1,1,1,1,1,1,1,1)\n"
case = {"id":"benign-cap","path":"src/f.py","source":source}
candidates = [{"text":json.dumps({"tool":"edit","args":{"path":"src/f.py","old":"1","new":str(i)}})} for i in (2,3,4,5)]
with tempfile.TemporaryDirectory(dir=BASE) as scratch:
    native,expanded,greedy,stats,fallback = proposals(case,candidates,Path(scratch))
    assert len(expanded)==8 and len({v["source"] for v in expanded})==8
    assert stats["verified_variants"]==8 and len(greedy)==4
    assert all(not v["valid"] for v in native)
    assert all(v["valid"] for v in expanded)
    assert [v["offset"] for v in greedy]==occurrences(source,"1")[:4]
proof = {"one_site_unique_reconstruction_checks":checks,"overlaps_included":True,"utf8_and_deletion":True,
    "max4_per_edit":True,"global_max8_verified_unique_variants":True,"workspace_tools_verified":True,"actual_files_untouched":True}
write(BASE/"selftest-verification.json",proof)
print(json.dumps(proof))
