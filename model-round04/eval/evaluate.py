"""Run the sealed confirmation suite after candidate selection is frozen."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path('D:/CodexScratch/orrery-coder-20261201')


def sha(path):
    with path.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def check_seal():
    seal=json.loads((HERE/'SEALED.json').read_text(encoding='utf8'))
    if not seal['sealed']or seal['tasks']!=10 or seal['eligible_for_training']is not False:
        raise ValueError('Invalid confirmation seal')
    for name,digest in seal['files'].items():
        if Path(name).name!=name or sha(HERE/name)!=digest:
            raise ValueError('Confirmation source changed: '+name)
    return seal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--label',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--repo',type=Path,default=ROOT/'worktree')
    p.add_argument('--assets',type=Path,default=ROOT/'eval')
    p.add_argument('--selection-receipt',type=Path,required=True,help='Pre-existing frozen candidate selection record')
    p.add_argument('--recover-literal-edits',action='store_true')
    args=p.parse_args()
    seal=check_seal()
    selection=args.selection_receipt.resolve(strict=True)
    selection_sha=sha(selection)
    if args.out.exists():p.error('Use a new output directory')
    # The selection file's exact bytes are bound before any task prompt is shown.
    sys.path.insert(0,str(args.repo.resolve(strict=True)))
    import orrery
    from orrery import tool_agent
    from orrery import tool_bench as original_bench
    spec=importlib.util.spec_from_file_location('round04_confirmation_adapter',HERE/'bench.py')
    bench=importlib.util.module_from_spec(spec);sys.modules[spec.name]=bench;spec.loader.exec_module(bench)
    if bench.fixture_digest()!=seal['fixture_sha256']:raise ValueError('Wrong suite identity')
    sys.modules['orrery.tool_bench']=bench;orrery.tool_bench=bench
    sys.argv=['tool_agent','--model',str(args.model.resolve(strict=True)),'--model-id',args.label,
              '--assets',str(args.assets.resolve(strict=True)),'--out',str(args.out.resolve()),
              '--device',args.device,'--max-actions','12','--max-new-tokens','192']
    if args.recover_literal_edits:sys.argv.append('--recover-literal-edits')
    tool_agent.main()
    check_seal()
    if sha(selection)!=selection_sha:raise ValueError('Selection changed during confirmation')
    report=json.loads((args.out/'summary.json').read_text(encoding='utf8'))
    if report['tasks']!=10 or report['fixture_sha256']!=seal['fixture_sha256']:
        raise ValueError('Incomplete confirmation run')
    (args.out/'confirmation-identity.json').write_text(json.dumps(dict(
        tasks=10,split='confirmation_only',eligible_for_training=False,
        selection_sha256=selection_sha,fixture_sha256=seal['fixture_sha256'],
        adapter_sha256=sha(HERE/'bench.py'),runner_sha256=sha(Path(__file__)),
        summary_sha256=sha(args.out/'summary.json'),
        model_identity=report['model_identity'],harness_mode=report['harness_mode']),indent=2)+'\n',encoding='utf8')
    print(json.dumps({'tasks':10,'passed':report['passed'],'fixture_sha256':seal['fixture_sha256']}))


if __name__=='__main__':main()
