"""Create a source-only rerun directory without archived exclusive-output files."""
from pathlib import Path
import argparse,json,shutil

ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();dest=a.output.resolve()
 if dest.exists():raise FileExistsError('Choose a new rerun directory')
 if dest.is_relative_to(ROOT):raise ValueError('Keep rerun outputs outside the archived package')
 manifest=json.loads((ROOT/'PACKAGE.json').read_text())
 fixed={'depth-data/dev.jsonl','depth-data/confirmation.jsonl','depth-data/proof.jsonl','depth-data/SEALED.json'}
 chosen=[n for n in manifest['files']if n.endswith('.py')or n in fixed]
 dest.mkdir(parents=True,exist_ok=False)
 for name in chosen:
  target=dest/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
 # The state-based depth probe expects its fixed tokenizer probes beside itself.
 for name in ('dev.jsonl','confirmation.jsonl','SEALED.json'):
  target=dest/'node-depth'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'depth-data'/name,target)
 print(dest)
 print('Fresh sources and shared depth fixtures copied; archived freeze/results files were omitted.')
if __name__=='__main__':main()
