"""Prepare a disposable source copy and a portable unified patch."""
from pathlib import Path
import hashlib,json,shutil,difflib
HERE=Path(__file__).resolve().parent
SOURCE=Path('D:/CodexScratch/orrery-coder-20261201/worktree/orrery')
WORK=HERE/'work'
MODEL='modeling_orrery.py'
def main():
    (WORK/'orrery/tests').mkdir(parents=True,exist_ok=True)
    for name in ('__init__.py','configuration_orrery.py',MODEL):shutil.copyfile(SOURCE/name,WORK/'orrery'/name)
    path=WORK/'orrery'/MODEL
    before=path.read_text(encoding='utf8')
    anchor='''        return_pure_ce: bool = False,
        return_dict: bool | None = True,'''
    assert before.count(anchor)==1
    after=before.replace(anchor,'''        return_pure_ce: bool = False,
        return_dict: bool | None = True,
        logits_to_keep: int | torch.Tensor = 0,''')
    anchor='''    ) -> CausalLMOutputWithPast:
        outputs = self.model('''
    assert after.count(anchor)==1
    after=after.replace(anchor,'''    ) -> CausalLMOutputWithPast:
        # Keep full-sequence logits/loss when labels are present. Inference may
        # project the last N positions, or a one-dimensional LongTensor index.
        if isinstance(logits_to_keep, torch.Tensor):
            if logits_to_keep.ndim != 1 or logits_to_keep.dtype != torch.long:
                raise ValueError("logits_to_keep indices must be a one-dimensional LongTensor")
        elif type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("logits_to_keep must be a nonnegative integer or LongTensor")
        outputs = self.model(''')
    anchor='''        else:
            logits = self.lm_head(h)
            if softcap > 0.0:'''
    assert after.count(anchor)==1
    after=after.replace(anchor,'''        else:
            positions = slice(None)
            if labels is None:
                positions = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(h[:, positions, :])
            if softcap > 0.0:''')
    anchor='''            "num_recursions": kwargs.get("num_recursions", None),
        }'''
    assert after.count(anchor)==1
    after=after.replace(anchor,'''            "num_recursions": kwargs.get("num_recursions", None),
            "logits_to_keep": kwargs.get("logits_to_keep", 0),
        }''')
    path.write_text(after,encoding='utf8',newline='\n')
    test=(HERE/'test_logits_to_keep.py').read_text(encoding='utf8')
    (WORK/'orrery/tests/test_logits_to_keep.py').write_text(test,encoding='utf8',newline='\n')
    patches=[]
    patches.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/orrery/'+MODEL,tofile='b/orrery/'+MODEL))
    patches.extend(difflib.unified_diff([],test.splitlines(True),fromfile='/dev/null',tofile='b/orrery/tests/test_logits_to_keep.py'))
    patch=HERE/'logits-to-keep.patch';patch.write_text(''.join(patches),encoding='utf8',newline='\n')
    report={'base_source_sha256':hashlib.sha256((SOURCE/MODEL).read_bytes()).hexdigest(),
            'base_source_lf_sha256':hashlib.sha256(before.encode()).hexdigest(),
            'patched_source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'patch_sha256':hashlib.sha256(patch.read_bytes()).hexdigest(),
            'source_commit':'05c97e289ea0bc2f67ad52534b1249820b186d94',
            'production_files_modified':False}
    (HERE/'manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
