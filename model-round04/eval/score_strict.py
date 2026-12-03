"""Summarize the original ten-task run and its predeclared overlap exclusions."""
from pathlib import Path
import argparse
import hashlib
import json

HERE=Path(__file__).resolve().parent


def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mask',type=Path,default=HERE/'overlap-mask.json');a=p.parse_args()
    suite=json.loads((HERE/'suite.json').read_text(encoding='utf8'));mask=json.loads(a.mask.read_text(encoding='utf8'));summary=json.loads(a.summary.read_text(encoding='utf8'))
    identity=sha(HERE/'suite.json')
    assert mask['fixture_sha256']==summary['fixture_sha256']==identity and mask['frozen_before_confirmation_scoring']
    assert len(summary['results'])==summary['tasks']==mask['all_tasks']==10
    expected={t['id']for t in suite['tasks']};rows={r['id']:r for r in summary['results']}
    assert rows.keys()==expected and len(rows)==len(summary['results'])
    strict=set(mask['strict_tasks']);substantive=expected-set(mask['substantive_only_excluded'])
    assert strict<=substantive<=expected and len(strict)==mask['strict_count']
    assert all(type(r['raw_model_success'])is bool for r in rows.values())
    def group(ids):
        return {'passed':sum(rows[k]['raw_model_success']for k in ids),'tasks':len(ids),
                'verified_passed_including_assistance':sum(bool(rows[k]['grade']['passed'])for k in ids)}
    result={'complete':True,'fixture_sha256':identity,'mask_sha256':sha(a.mask),'summary_sha256':sha(a.summary),
            'model_identity':summary['model_identity'],'harness_mode':summary['harness_mode'],
            'all_ten':group(expected),'exclude_any_full_function_match':group(strict),
            'exclude_substantive_full_function_matches':group(substantive),
            'excluded_from_strict':len(expected-strict),'interpretation':'Both full and strict views are fixed before model scoring; the ten task prompts and grading rules are unchanged.',
            'split':'confirmation_only','eligible_for_training':False}
    assert result['all_ten']['passed']==summary['passed']
    if a.out.exists():raise FileExistsError('Keep the original score receipt')
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:result[k]for k in ['all_ten','exclude_any_full_function_match','exclude_substantive_full_function_matches']}))


if __name__=='__main__':main()
