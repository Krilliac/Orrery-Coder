"""Real tiny CPU updates prove clock boundaries, immutable snapshots and resume."""
import json
from types import SimpleNamespace

import pytest
import torch

from orrery import OrreryForCausalLM
from orrery.checkpointing import load_state_file
from orrery.grow_model import grow_orrery
import orrery.posttrain_code as sft
from orrery.tests.test_posttrain_code import fixture_model


class UpdateClock:
    def __init__(self):self.value=0.0
    def monotonic(self):return self.value


def setup(tmp_path,mode='full',steps=4,eval_every=1):
    torch.set_num_threads(1)
    source,tokenizer=fixture_model(tmp_path)
    tune=[]
    if mode=='sparse-low-rank':
        grown=tmp_path/'grown'
        grow_orrery(source,grown,num_experts=5,num_experts_per_tok=5,enable_engram=True,
                    engram_num_buckets=64,engram_dim=16,engram_num_heads=4,engram_device='cpu')
        source=grown
        tune=['--tune','sparse-low-rank','--low-rank-rank','8','--low-rank-engram-val-proj']
    train=tmp_path/'train.jsonl';validation=tmp_path/'validation.jsonl'
    train.write_text('\n'.join(json.dumps({'prompt':f'Add inputs {index}','response':'def add(a,b):\n    return a+b'}) for index in range(5)))
    validation.write_text(json.dumps({'prompt':'Combine fresh values','response':'def add(a,b):\n    return a+b'}))
    return ['--model',str(source),'--train',str(train),'--validation',str(validation),'--steps',str(steps),
            '--device','cpu','--attn-backend','auto','--max-length','128','--batch-size','1','--grad-accum','1',
            '--lr','.0003','--warmup','1','--eval-every',str(eval_every),'--save-every','4','--log-every','4',*tune]


def install_clock(monkeypatch):
    clock=UpdateClock();original=torch.optim.AdamW.step
    def real_update(*args,**kwargs):
        result=original(*args,**kwargs)
        clock.value+=1.0
        return result
    monkeypatch.setattr(torch.optim.AdamW,'step',real_update)
    monkeypatch.setattr(sft,'time',SimpleNamespace(monotonic=clock.monotonic))
    return clock


def snapshot_hashes(folder):
    return {str(path.relative_to(folder)):sft.file_sha256(path) for path in folder.rglob('*') if path.is_file()}


@pytest.mark.parametrize('mode',['full','sparse-low-rank'])
def test_clock_stop_resume_matches_continuous_best_last_and_schedule(tmp_path,monkeypatch,mode):
    common=setup(tmp_path,mode)
    full=tmp_path/'full';resumed=tmp_path/'resumed'
    sft.main(common+['--out',str(full)])
    assert not (full/'clock-result.json').exists()
    clock=install_clock(monkeypatch)
    result=sft.main(common+['--out',str(resumed),'--max-train-seconds','1.5'])
    assert result['step']==2 and result['planned_steps']==4 and result['stopped_by_clock']
    snapshot=resumed/'clock_snapshots/step-000002'
    assert result['export_root']==str(snapshot.resolve())
    assert (snapshot/'best/export_integrity.json').is_file() and (snapshot/'last/export_integrity.json').is_file()
    assert not (resumed/'best').exists() and not (resumed/'last').exists()
    state=load_state_file(resumed/'state.pt',mmap=True)
    assert state['step']==2 and state['clock_controlled']
    assert 'max_train_seconds' not in state['run_config']
    assert state['current_validation_loss'] is not None
    before=snapshot_hashes(snapshot)
    clock.value=0
    completed=sft.main(common+['--out',str(resumed),'--resume',str(resumed/'state.pt')])
    assert completed['step']==4 and not completed['stopped_by_clock']
    receipt=json.loads((resumed/'clock-result.json').read_text())
    assert receipt['current_step']==receipt['planned_steps']==4
    assert receipt['export_root']==str(resumed.resolve()) and not receipt['stopped_by_clock']
    assert before==snapshot_hashes(snapshot)
    for role in ('best','last'):
        left=OrreryForCausalLM.from_pretrained(full/role,local_files_only=True)
        right=OrreryForCausalLM.from_pretrained(resumed/role,local_files_only=True)
        for name,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[name],atol=0,rtol=0)
    continuous=load_state_file(full/'state.pt',mmap=True)
    restored=load_state_file(resumed/'state.pt',mmap=True)
    assert continuous['optimizer']['param_groups']==restored['optimizer']['param_groups']
    for name,value in continuous['model'].items():torch.testing.assert_close(value,restored['model'][name],atol=0,rtol=0)


def test_clock_boundary_forces_validation_and_state_off_periodic_schedule(tmp_path,monkeypatch):
    common=setup(tmp_path,eval_every=10)
    install_clock(monkeypatch)
    observed=[];original=sft.evaluate
    def evaluate(*args,**kwargs):
        result=original(*args,**kwargs);observed.append(result);return result
    monkeypatch.setattr(sft,'evaluate',evaluate)
    out=tmp_path/'clock'
    result=sft.main(common+['--out',str(out),'--max-train-seconds','1.5'])
    state=load_state_file(out/'state.pt')
    assert len(observed)==2  # initial step zero and forced optimizer boundary.
    assert state['step']==result['step']==2
    assert state['current_validation_loss']==observed[-1]
    best=load_state_file(sft.best_blob_path(out,state['best_reference']),mmap=True)
    selected=OrreryForCausalLM.from_pretrained(out/'clock_snapshots/step-000002/best',local_files_only=True)
    for name,value in best.items():torch.testing.assert_close(value,selected.state_dict()[name],atol=0,rtol=0)


def test_timed_completion_and_resume_of_pre_clock_state(tmp_path,monkeypatch):
    common=setup(tmp_path,steps=2)
    out=tmp_path/'run'
    sft.main(common+['--out',str(out),'--stop-after-step','1'])
    old=load_state_file(out/'state.pt')
    assert 'clock_controlled' not in old and 'max_train_seconds' not in old['run_config']
    install_clock(monkeypatch)
    result=sft.main(common+['--out',str(out),'--resume',str(out/'state.pt'),'--max-train-seconds','100'])
    assert result['step']==2 and not result['stopped_by_clock']
    assert result['export_root']==str(out.resolve())
    assert not (out/'clock_snapshots').exists()
    assert json.loads((out/'clock-result.json').read_text())['stopped_by_clock'] is False


def test_interrupted_clock_sealing_never_claims_complete_and_adopts_without_overwrite(tmp_path,monkeypatch):
    common=setup(tmp_path)
    install_clock(monkeypatch)
    out=tmp_path/'run';original=sft.export_model
    def interrupt(model,tokenizer,directory,metadata,**kwargs):
        if directory.name=='best':raise RuntimeError('authored interruption before clock best export')
        return original(model,tokenizer,directory,metadata,**kwargs)
    monkeypatch.setattr(sft,'export_model',interrupt)
    with pytest.raises(RuntimeError,match='authored interruption'):
        sft.main(common+['--out',str(out),'--max-train-seconds','1.5'])
    assert not (out/'clock-result.json').exists()
    snapshot=out/'clock_snapshots/step-000002';before=snapshot_hashes(snapshot/'last')
    assert load_state_file(out/'state.pt')['step']==2
    monkeypatch.setattr(sft,'export_model',original)
    ticks=iter([0.0,1.0])
    monkeypatch.setattr(sft,'time',SimpleNamespace(monotonic=lambda:next(ticks,1.0)))
    result=sft.main(common+['--out',str(out),'--resume',str(out/'state.pt'),'--max-train-seconds','.1'])
    assert result['step']==2 and result['stopped_by_clock']
    assert before==snapshot_hashes(snapshot/'last')
    assert (snapshot/'best/export_integrity.json').is_file()
    assert json.loads((out/'clock-result.json').read_text())['step']==2


@pytest.mark.parametrize('value',['0','-1','nan','inf','-inf'])
def test_clock_cap_requires_positive_finite_value_before_loading(value):
    args=['--model','unused','--train','unused','--validation','unused','--out','unused','--steps','4',
          '--device','cpu','--max-train-seconds='+value]
    with pytest.raises(ValueError,match='positive and finite'):sft.main(args)


def test_clock_cap_is_mutually_exclusive_with_manual_step_stop():
    with pytest.raises(SystemExit):
        sft.build_parser().parse_args(['--model','unused','--train','unused','--validation','unused','--out','unused',
                                       '--steps','4','--stop-after-step','1','--max-train-seconds','10'])
