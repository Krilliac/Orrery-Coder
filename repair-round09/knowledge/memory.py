"""Project-scoped, source-grounded persistent reference memory. No network or host commands."""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ORRERY = Path(r"D:/CodexScratch/orrery-coder-20261201/worktree")
sys.path.insert(0,str(ORRERY))
from orrery.coder_references import ReferenceLibrary

def now():return datetime.now(timezone.utc).isoformat()
def digest(value):return hashlib.sha256(value if isinstance(value,bytes) else value.encode()).hexdigest()
def packed(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def normalized(value):return ' '.join(value.casefold().split())
def terms(value):return set(re.findall(r'[a-z0-9_]+',value.casefold()))-{'the','a','of','in','for','to','is','and','what','project'}
DENIED = ('password','secret','credential','api_key','access_token','private_key','chat_history','user_prompt')

def sensitive(value):return any(word in value.casefold() for word in DENIED)
def short_answer(value):
    encoded = packed(value)
    if len(encoded)>512:raise ValueError('Fact value exceeds bounded answer size')
    return value if isinstance(value,str) else encoded


class PersistentReferenceLibrary(ReferenceLibrary):
    """Duck/subclass-compatible with ReferenceLibrary.lookup({'query':...}) and run_episode."""
    def __init__(self,db_path,catalog_path,scope,*,max_retries=2):
        super().__init__()
        if not isinstance(scope,str) or not 1<=len(scope)<=100:raise ValueError('Bounded explicit project scope required')
        if not 1<=max_retries<=3:raise ValueError('Retry bound must be1..3')
        self.path=Path(db_path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.catalog_path=Path(catalog_path).resolve();self.scope=scope;self.max_retries=max_retries
        self.db=sqlite3.connect(self.path,timeout=5);self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON');self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS sources(scope TEXT,id TEXT,path TEXT,kind TEXT,digest TEXT,spec_digest TEXT,revision TEXT,status TEXT,checked TEXT,PRIMARY KEY(scope,id));
        CREATE TABLE IF NOT EXISTS facts(id TEXT PRIMARY KEY,scope TEXT,source_id TEXT,logical_key TEXT,question TEXT,question_hash TEXT,answer TEXT,evidence TEXT,evidence_digest TEXT,source_digest TEXT,revision TEXT,status TEXT,verification TEXT,confidence REAL,tag TEXT,uses INTEGER DEFAULT 0,observed_successes INTEGER DEFAULT 0,reason TEXT,created TEXT);
        CREATE INDEX IF NOT EXISTS facts_scope_status ON facts(scope,status,question_hash);
        CREATE TABLE IF NOT EXISTS gaps(scope TEXT,question_hash TEXT,reason TEXT,epoch TEXT,research_key TEXT,attempts INTEGER DEFAULT 0,status TEXT,created TEXT,updated TEXT,PRIMARY KEY(scope,question_hash,reason,epoch));
        CREATE TABLE IF NOT EXISTS uses(id INTEGER PRIMARY KEY,scope TEXT,fact_id TEXT,query_hash TEXT,kind TEXT,evidence_digest TEXT,passed INTEGER,created TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,scope TEXT,kind TEXT,source_id TEXT,fact_id TEXT,detail TEXT,created TEXT);
        ''')
        self.db.commit();self._judge=None;self.last_reconcile={}

    def close(self):
        if self._judge:self._judge.close();self._judge=None
        self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def _catalog(self):
        if self.catalog_path.stat().st_size>65536:raise ValueError('Catalog exceeds64KiB')
        with self.catalog_path.open('rb') as stream:raw=stream.read(65537)
        if len(raw)>65536:raise ValueError('Catalog exceeds64KiB')
        value=json.loads(raw.decode('utf-8'))
        if not isinstance(value,dict) or value.get('schema')!='orrery-local-knowledge-v1' or value.get('scope')!=self.scope:raise ValueError('Catalog schema/scope mismatch')
        sources=value.get('sources',[])
        if not isinstance(sources,list) or len(sources)>32 or any(not isinstance(s,dict) or not isinstance(s.get('id'),str) or not 1<=len(s['id'])<=100 for s in sources) or len({s['id'] for s in sources})!=len(sources):raise ValueError('Bounded unique source registrations required')
        if not isinstance(value.get('probes',{}),dict) or len(value.get('probes',{}))>16:raise ValueError('Bounded registered probe mapping required')
        return value

    def _event(self,kind,source_id=None,fact_id=None,detail=''):
        self.db.execute('INSERT INTO events(scope,kind,source_id,fact_id,detail,created) VALUES(?,?,?,?,?,?)',(self.scope,kind,source_id,fact_id,detail[:500],now()))

    def _epoch(self):
        values=[tuple(r) for r in self.db.execute('SELECT id,digest,spec_digest,status FROM sources WHERE scope=? ORDER BY id',(self.scope,))]
        return digest(packed(values))

    def _queue(self,question_hash,reason,research_key=''):
        count=self.db.execute("SELECT count(*) FROM gaps WHERE scope=? AND status='pending'",(self.scope,)).fetchone()[0]
        if count>=128:return False
        self.db.execute('INSERT OR IGNORE INTO gaps VALUES(?,?,?,?,?,0,?,?,?)',(self.scope,question_hash,reason,self._epoch(),research_key[:100],'pending',now(),now()))
        self.db.commit();return True

    def _source_file(self,spec):
        relative=spec.get('path','')
        if not isinstance(relative,str):raise ValueError('Registered source path must be text')
        pieces=relative.replace('\\','/').split('/')
        if not relative or any(p in ('','.','..') for p in pieces) or ':' in relative or sensitive(relative) or any(p.casefold() in ('.git','.codex','.claude','.ssh','.env') or 'history' in p.casefold() or 'prompt' in p.casefold() for p in pieces):raise ValueError('Unapproved source path')
        root=self.catalog_path.parent
        path=root/relative
        if path.is_symlink() or not path.resolve().is_relative_to(root):raise ValueError('Registered source escapes catalog root')
        if not path.is_file():raise FileNotFoundError('Registered source is missing')
        if path.stat().st_size>65536:raise ValueError('Source exceeds64KiB')
        return path

    def _probe(self,probe,value):
        if not isinstance(probe,dict):raise ValueError('Registered probe must be an object')
        expression=probe.get('expression')
        if not isinstance(probe,dict) or probe.get('kind')!='wasi_expression' or not isinstance(expression,str) or len(expression)>512:raise ValueError('Only bounded registered WASI expressions are supported')
        ast.parse(expression,mode='eval')
        if self._judge is None:
            import sysconfig
            if not os.environ.get('PROCESSOR_ARCHITECTURE') and sysconfig.get_platform()=='win-amd64':os.environ['PROCESSOR_ARCHITECTURE']='AMD64'
            os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2')
            assets=ORRERY.parent/'eval/wasm'
            sys.path.append(str(assets/'runtime-env/Lib/site-packages'))
            from orrery.wasm_python_eval import WasmPythonJudge
            self._judge=WasmPythonJudge(assets/'runtime',seconds=1.0,fuel=1500000000,memory_mib=192,output_bytes=1000)
        source="import json\ndef probe():\n    return json.dumps(("+expression+"),sort_keys=True,ensure_ascii=False,separators=(',',':'))\n"
        tests=['assert probe() == '+repr(packed(value))]
        result=self._judge.check(source,tests)
        return result['passed'],{'kind':'wasi_behavior','passed':result['passed'],'engine':'pinned CPython3.12 WASI',
            'program_sha256':digest(source),'assertions_sha256':digest(packed(tests)),'status':result['status'],'fuel_used':result.get('fuel_used')}

    def _records(self,spec,document):
        if spec['kind']=='json_settings':
            descriptions=spec.get('facts',[])
            if len(descriptions)>128:raise ValueError('Too many selected settings')
            for description in descriptions:
                if sensitive(packed(description)):continue
                value=document
                try:
                    for part in description['pointer']:value=value[part]
                except (KeyError,TypeError,IndexError):continue
                yield description['id'],description['question'],value,packed({'pointer':description['pointer'],'value':value}),None,False
        elif spec['kind']=='fact_notes':
            allowed=spec.get('fact_ids',[])
            if not isinstance(allowed,list) or not 1<=len(allowed)<=128:raise ValueError('Explicit fact IDs required')
            raw_records=document.get('facts',[])
            records={r['id']:r for r in raw_records}
            if len(records)!=len(raw_records):raise ValueError('Duplicate source fact ID')
            for key in allowed:
                if key not in records:continue
                record=records[key]
                if sensitive(key+' '+record.get('question','')):continue
                value=record.get('value')
                evidence=packed({'id':key,'value':value,'excerpt':record.get('excerpt','')})
                yield key,record['question'],value,evidence,record.get('probe_id'),bool(record.get('retracted'))
        else:raise ValueError('Unregistered source kind')

    def reconcile(self,*,force=False,deadline=None):
        catalog=self._catalog();specs=catalog['sources'];active={s['id'] for s in specs}
        initial_active={r[0] for r in self.db.execute("SELECT id FROM facts WHERE scope=? AND status IN ('verified','conflict','pending')",(self.scope,))}
        failed=[];deferred=[]
        stats={'checked':0,'new_verified':0,'reverified':0,'retired':0,'rejected':0,'conflicts':0,'cached_sources':0,'budget_exhausted':False}
        for old in self.db.execute('SELECT id FROM sources WHERE scope=?',(self.scope,)).fetchall():
            if old['id'] not in active:
                self.db.execute("UPDATE sources SET status='withdrawn',checked=? WHERE scope=? AND id=?",(now(),self.scope,old['id']))
                stats['retired']+=self.db.execute("UPDATE facts SET status='stale',reason='source registration withdrawn' WHERE scope=? AND source_id=? AND status IN ('verified','conflict','pending')",(self.scope,old['id'])).rowcount
        for spec in specs:
            if deadline is not None and time.monotonic()>=deadline:stats['budget_exhausted']=True;break
            source_id=spec['id'];stats['checked']+=1
            spec_hash=digest(packed({'source':spec,'probes':catalog.get('probes',{})}))
            previous=self.db.execute('SELECT * FROM sources WHERE scope=? AND id=?',(self.scope,source_id)).fetchone()
            status,raw_hash,document='ready','',None
            try:
                if spec.get('trusted') is not True:
                    status='unverified'
                else:
                    path=self._source_file(spec)
                    with path.open('rb') as stream:raw=stream.read(65537)
                    if len(raw)>65536:raise ValueError('Source exceeds64KiB')
                    raw_hash=digest(raw);document=json.loads(raw.decode('utf-8'))
                    if not isinstance(document,dict):raise ValueError('Registered source must be a JSON object')
            except FileNotFoundError:status='missing'
            except (OSError,ValueError,TypeError,UnicodeError,RecursionError):status='rejected'
            revision=str(spec.get('revision','content-addressed'))[:100]
            pending=self.db.execute("SELECT count(*) FROM facts WHERE scope=? AND source_id=? AND status='pending'",(self.scope,source_id)).fetchone()[0]
            unchanged=previous and previous['digest']==raw_hash and previous['spec_digest']==spec_hash and previous['status']==status
            if unchanged and not force and not pending:
                stats['cached_sources']+=1;continue
            self.db.execute('INSERT INTO sources VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(scope,id) DO UPDATE SET path=excluded.path,kind=excluded.kind,digest=excluded.digest,spec_digest=excluded.spec_digest,revision=excluded.revision,status=excluded.status,checked=excluded.checked',
                (self.scope,source_id,spec.get('path',''),spec.get('kind',''),raw_hash,spec_hash,revision,status,now()))
            stats['retired']+=self.db.execute("UPDATE facts SET status='stale',reason='source changed or revalidation requested' WHERE scope=? AND source_id=? AND status IN ('verified','conflict','pending')",(self.scope,source_id)).rowcount
            if status!='ready':
                self._event('source_unavailable',source_id,detail=status);continue
            try:records=list(self._records(spec,document))
            except (ValueError,TypeError,KeyError):
                self.db.execute("UPDATE sources SET status='rejected' WHERE scope=? AND id=?",(self.scope,source_id));stats['rejected']+=1;continue
            for key,question,value,evidence,probe_id,retracted in records:
                if deadline is not None and (time.monotonic()>=deadline or probe_id and deadline-time.monotonic()<2.5):
                    stats['budget_exhausted']=True
                    self.db.execute("UPDATE sources SET status='pending' WHERE scope=? AND id=?",(self.scope,source_id))
                    self.db.execute("UPDATE facts SET status='pending',reason='bounded revalidation deferred' WHERE scope=? AND source_id=? AND status='verified'",(self.scope,source_id))
                    deferred.append((digest(normalized(question)),source_id));break
                if not isinstance(question,str) or not 1<=len(question)<=300 or len(evidence)>1800 or sensitive(question+' '+evidence):stats['rejected']+=1;continue
                try:answer=short_answer(value)
                except (TypeError,ValueError):stats['rejected']+=1;continue
                qhash=digest(normalized(question));fact_id=digest(packed([self.scope,source_id,key,raw_hash,spec_hash,revision,answer]))
                verification={'kind':'registered_local_source','source_verified':True};fact_status='retracted' if retracted else 'verified';confidence=0.95
                if probe_id and not retracted:
                    try:passed,verification=self._probe(catalog.get('probes',{})[probe_id],value)
                    except (KeyError,ValueError,RuntimeError,ImportError,OSError):passed=False;verification={'kind':'wasi_behavior','passed':False,'status':'probe_configuration_or_runtime_error'}
                    if not passed:fact_status='rejected';confidence=0.0
                    else:confidence=1.0
                old_fact=self.db.execute('SELECT id FROM facts WHERE id=?',(fact_id,)).fetchone()
                self.db.execute('''INSERT INTO facts(id,scope,source_id,logical_key,question,question_hash,answer,evidence,evidence_digest,source_digest,revision,status,verification,confidence,tag,reason,created)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET status=excluded.status,verification=excluded.verification,confidence=excluded.confidence,reason=excluded.reason''',
                    (fact_id,self.scope,source_id,key,question,qhash,answer,evidence,digest(evidence),raw_hash,revision,fact_status,packed(verification),confidence,spec.get('tag','registered_project_source'),'current source support' if fact_status=='verified' else fact_status,now()))
                if fact_status=='verified':stats['reverified' if old_fact else 'new_verified']+=1
                elif fact_status=='rejected':stats['rejected']+=1;failed.append((qhash,source_id))
                self._event('fact_'+fact_status,source_id,fact_id)
        # Conflict quarantine is scoped and based on current supported source revisions only.
        self.db.execute("UPDATE facts SET status='verified' WHERE scope=? AND status='conflict' AND EXISTS(SELECT 1 FROM sources s WHERE s.scope=facts.scope AND s.id=facts.source_id AND s.digest=facts.source_digest AND s.status='ready')",(self.scope,))
        conflicts=self.db.execute("SELECT question_hash FROM facts WHERE scope=? AND status='verified' GROUP BY question_hash HAVING count(DISTINCT answer)>1",(self.scope,)).fetchall()
        for row in conflicts:
            stats['conflicts']+=self.db.execute("UPDATE facts SET status='conflict',reason='current sources disagree' WHERE scope=? AND question_hash=? AND status='verified'",(self.scope,row['question_hash'])).rowcount
        self.db.execute("UPDATE gaps SET status='resolved',updated=? WHERE scope=? AND status IN ('pending','unresolved') AND question_hash IN(SELECT question_hash FROM facts WHERE scope=? AND status='verified')",(now(),self.scope,self.scope))
        current_active={r[0] for r in self.db.execute("SELECT id FROM facts WHERE scope=? AND status IN ('verified','conflict','pending')",(self.scope,))}
        stats['retired']=len(initial_active-current_active)
        self.db.commit()
        for qhash,source_id in failed:self._queue(qhash,'failed_verification',source_id)
        for qhash,source_id in deferred:self._queue(qhash,'source_changed',source_id)
        self.last_reconcile=stats
        return stats

    def _receipt(self,**updates):
        return {'tool':'docs','ok':False,'status':'not_found','returncode':1,'stdout':'','stderr':'','changes':[],'truncated':False,**updates}

    def lookup(self,args):
        if not isinstance(args,dict) or set(args)!={'query'} or not isinstance(args['query'],str) or not 1<=len(args['query'])<=300:
            return self._receipt(status='rejected',stderr='Provide one bounded query;catalog and scope are owner configured.')
        query=args['query'];qhash=digest(normalized(query))
        try:self.reconcile()
        except (OSError,ValueError,sqlite3.Error,RecursionError):return self._receipt(status='source_error',stderr='Registered source catalog could not be verified.')
        facts=[dict(r) for r in self.db.execute("SELECT * FROM facts WHERE scope=? AND status='verified'",(self.scope,))]
        ranked=[];keywords=terms(query)
        for fact in facts:
            exact=normalized(query)==normalized(fact['question'])
            score=1.0 if exact else len(keywords&terms(fact['question']))/max(1,len(keywords))
            if score>0:ranked.append((-score,fact['question'],fact['id'],fact))
        ranked.sort(key=lambda item:item[:3])
        if not ranked or -ranked[0][0]<0.5:
            self._queue(qhash,'miss')
            return self._receipt(stderr='No supported in-catalog fact matches. A hash-only bounded research gap was queued.',knowledge={'scope':self.scope,'queued':True,'raw_query_stored':False})
        score=-ranked[0][0];fact=ranked[0][3]
        if len(ranked)>1 and ranked[1][0]==ranked[0][0] and ranked[1][3]['answer']!=fact['answer']:
            self._queue(qhash,'low_confidence',fact['source_id'])
            return self._receipt(status='ambiguous',stderr='Registered evidence does not identify one answer confidently.')
        source_label=f"{fact['source_id']} revision={fact['revision']} sha256={fact['source_digest']}"
        library=ReferenceLibrary({fact['question']:{'text':'Answer: '+fact['answer']+'\nEvidence: '+fact['evidence'],'source':source_label}})
        receipt=library.lookup({'query':query})
        if not receipt['ok']:return self._receipt(status='low_confidence',stderr='Source lookup did not reproduce the match.')
        self.db.execute('UPDATE facts SET uses=uses+1 WHERE id=?',(fact['id'],))
        self.db.execute('INSERT INTO uses(scope,fact_id,query_hash,kind,created) VALUES(?,?,?,?,?)',(self.scope,fact['id'],qhash,'retrieved',now()))
        self.db.commit()
        receipt['knowledge']={'scope':self.scope,'fact_id':fact['id'],'answer':fact['answer'],'status':'verified','source_id':fact['source_id'],
            'source_sha256':fact['source_digest'],'revision':fact['revision'],'evidence_digest':fact['evidence_digest'],'verification':json.loads(fact['verification']),
            'confidence':min(score,fact['confidence']),'raw_query_stored':False}
        if score<0.8:self._queue(qhash,'low_confidence',fact['source_id'])
        return receipt

    def ask(self,query):return self.lookup({'query':query})
    def recall(self,query):return self.lookup({'query':query})

    def learn(self,query,*,confidence=1.0,verification_passed=True):
        if not isinstance(query,str) or not 1<=len(query)<=300:raise ValueError('Bounded research question required')
        if not isinstance(confidence,(int,float)) or not 0<=confidence<=1:raise ValueError('Confidence must be bounded0..1')
        reason='failed_verification' if not verification_passed else 'low_confidence' if confidence<0.8 else None
        return {'queued':self._queue(digest(normalized(query)),reason) if reason else False,'raw_query_stored':False,'fact_created':False}

    def observe(self,fact_id,*,passed,evidence_digest):
        if not isinstance(evidence_digest,str) or len(evidence_digest)!=64 or any(c not in '0123456789abcdef' for c in evidence_digest):raise ValueError('Actual external evidence digest required')
        fact=self.db.execute('SELECT * FROM facts WHERE scope=? AND id=?',(self.scope,fact_id)).fetchone()
        if not fact:raise ValueError('Unknown project fact')
        self.db.execute('INSERT INTO uses(scope,fact_id,kind,evidence_digest,passed,created) VALUES(?,?,?,?,?,?)',(self.scope,fact_id,'externally_observed_use',evidence_digest,int(passed),now()))
        if passed:self.db.execute('UPDATE facts SET observed_successes=observed_successes+1 WHERE id=? AND status=\'verified\'',(fact_id,))
        else:
            self.db.execute("UPDATE facts SET status='pending',reason='external verification failure;recheck source/probe' WHERE id=?",(fact_id,))
            self._queue(fact['question_hash'],'failed_verification',fact['source_id'])
        self.db.commit();return {'recorded':True,'passed':bool(passed),'source_truth_promoted':False}

    def research(self,*,max_jobs=4,max_rounds=2,max_seconds=10):
        if not 1<=max_jobs<=16 or not 1<=max_rounds<=4 or not 1<=max_seconds<=30:raise ValueError('Bounded research budget required')
        started=time.monotonic();done=0;rounds=0;stop='idle';changes=[]
        for _ in range(max_rounds):
            if time.monotonic()-started>=max_seconds:stop='time_budget';break
            retry_failed=self.db.execute("SELECT count(*) FROM gaps WHERE scope=? AND status='pending' AND reason='failed_verification' AND attempts<?",(self.scope,self.max_retries)).fetchone()[0]
            rounds+=1;stats=self.reconcile(force=bool(retry_failed),deadline=started+max_seconds);changes.append(stats)
            if stats['budget_exhausted']:stop='time_budget';break
            jobs=self.db.execute("SELECT * FROM gaps WHERE scope=? AND status='pending' AND attempts<? ORDER BY CASE reason WHEN 'failed_verification' THEN 0 WHEN 'source_changed' THEN 1 WHEN 'low_confidence' THEN 2 ELSE 3 END,created LIMIT ?",(self.scope,self.max_retries,max_jobs-done)).fetchall()
            if not jobs:stop='no_due_gaps';break
            for job in jobs:
                attempts=job['attempts']+1
                status='unresolved' if attempts>=self.max_retries else 'pending'
                self.db.execute('UPDATE gaps SET attempts=?,status=?,updated=? WHERE scope=? AND question_hash=? AND reason=? AND epoch=?',(attempts,status,now(),self.scope,job['question_hash'],job['reason'],job['epoch']))
                done+=1
            self.db.commit()
            if done>=max_jobs:stop='job_budget';break
            if not stats['new_verified'] and not stats['retired']:stop='no_new_evidence';break
        return {'jobs_attempted':done,'rounds':rounds,'stop':stop,'seconds':time.monotonic()-started,'changes':changes,'raw_queries_stored':False}

    def export(self,path,*,used_only=False):
        self.reconcile(force=True)
        facts=self.db.execute("SELECT * FROM facts WHERE scope=? AND status='verified' ORDER BY question,id",(self.scope,)).fetchall()
        rows=[]
        for fact in facts:
            if used_only and not fact['uses']:continue
            source=self.db.execute('SELECT path FROM sources WHERE scope=? AND id=?',(self.scope,fact['source_id'])).fetchone()
            row={'schema':'orrery-verified-knowledge-row-v1','approved':True,'question':fact['question'],'answer':fact['answer'],'scope':self.scope,'fact_id':fact['id'],'source_id':fact['source_id'],
                'source_revision':fact['revision'],'source_sha256':fact['source_digest'],'evidence':fact['evidence'],'evidence_digest':fact['evidence_digest'],
                'source_path':source['path'],'catalog_sha256':digest(self.catalog_path.read_bytes()),
                'status':'verified','verification':json.loads(fact['verification']),'tag':fact['tag'],'use_count':fact['uses'],'observed_successes':fact['observed_successes'],
                'messages':[{'role':'system','content':'Answer this project-scoped question using the verified local reference. Return only the short answer.'},
                    {'role':'user','content':fact['question']},{'role':'assistant','content':fact['answer']}]}
            rows.append(row)
        with Path(path).open('x',encoding='utf-8') as stream:
            for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        return {'rows':len(rows),'scope':self.scope,'sha256':digest(Path(path).read_bytes()),'weight_update_performed':False}

    def validate_record(self,row):
        """Validate a prior export against live registrations and source/probe support."""
        self.reconcile()
        if not isinstance(row,dict) or row.get('scope')!=self.scope:return {'valid':False,'reason':'scope_mismatch'}
        if row.get('status')!='verified' or row.get('approved',True) is not True:return {'valid':False,'reason':'row_not_approved_verified'}
        if row.get('schema','orrery-verified-knowledge-row-v1')!='orrery-verified-knowledge-row-v1':return {'valid':False,'reason':'row_schema_mismatch'}
        fact=self.db.execute('SELECT * FROM facts WHERE scope=? AND id=?',(self.scope,row.get('fact_id'))).fetchone()
        if not fact or fact['status']!='verified':return {'valid':False,'reason':'fact_not_current_verified'}
        expected={'source_id':fact['source_id'],'source_sha256':fact['source_digest'],'source_revision':fact['revision'],
            'question':fact['question'],'answer':fact['answer'],'evidence_digest':fact['evidence_digest'],'evidence':fact['evidence']}
        if any(row.get(key)!=value for key,value in expected.items()):return {'valid':False,'reason':'export_or_evidence_mismatch'}
        if digest(row['evidence'])!=row['evidence_digest']:return {'valid':False,'reason':'evidence_digest_mismatch'}
        source=self.db.execute('SELECT status,digest,path FROM sources WHERE scope=? AND id=?',(self.scope,fact['source_id'])).fetchone()
        if 'source_path' in row and row['source_path']!=source['path']:return {'valid':False,'reason':'source_path_mismatch'}
        if row.get('tag')!=fact['tag']:return {'valid':False,'reason':'source_tag_mismatch'}
        proof=json.loads(fact['verification']);supplied=row.get('verification',{})
        if any(supplied.get(key)!=proof.get(key) for key in ('kind','source_verified','passed','engine','program_sha256','assertions_sha256')):return {'valid':False,'reason':'verification_evidence_mismatch'}
        messages=[{'role':'system','content':'Answer this project-scoped question using the verified local reference. Return only the short answer.'},
            {'role':'user','content':fact['question']},{'role':'assistant','content':fact['answer']}]
        if 'messages' in row and row['messages']!=messages:return {'valid':False,'reason':'supervised_message_mismatch'}
        valid=bool(source and source['status']=='ready' and source['digest']==fact['source_digest'])
        return {'valid':valid,'status':'verified' if valid else 'stale','approved':valid,'source_sha256':fact['source_digest'],'evidence_digest':fact['evidence_digest']}

    def status(self):
        return {'scope':self.scope,'facts':{r[0]:r[1] for r in self.db.execute('SELECT status,count(*) FROM facts WHERE scope=? GROUP BY status',(self.scope,))},
            'gaps':{r[0]:r[1] for r in self.db.execute('SELECT status,count(*) FROM gaps WHERE scope=? GROUP BY status',(self.scope,))},
            'retrievals':self.db.execute("SELECT count(*) FROM uses WHERE scope=? AND kind='retrieved'",(self.scope,)).fetchone()[0]}


def run_episode_with_memory(actor,request,tools,library,max_actions=12,*,verify=None):
    """Existing real docs path plus evidence feedback; actor/model creation remains caller-owned.

    verify,if supplied,must be an owner-defined checker returning an actual passed Boolean.
    It must not eval/exec model-generated text on the host. No model or commands are started here.
    """
    from orrery.tool_agent import run_episode
    episode=run_episode(actor,request,tools,library,max_actions=max_actions)
    used=[];queries=[]
    for event in episode['events']:
        if event.get('action',{}).get('tool')=='docs':
            queries.append(event['action']['args']['query'])
            knowledge=event.get('observation',{}).get('knowledge',{})
            if knowledge.get('fact_id'):used.append(knowledge['fact_id'])
    failed=any(e.get('action',{}).get('tool')=='tests' and e.get('observation',{}).get('returncode') not in (None,0) for e in episode['events'])
    confidence=(episode.get('completion') or {}).get('confidence') or 0.0
    if failed or confidence<0.8:
        for query in queries:library.learn(query,confidence=confidence,verification_passed=not failed)
    observed=None
    if verify is not None:
        observed=verify(episode)
        if not isinstance(observed,dict) or type(observed.get('passed')) is not bool:raise ValueError('Owner checker must return an actual passed Boolean')
        evidence_hash=digest(packed(observed))
        for fact_id in dict.fromkeys(used):library.observe(fact_id,passed=observed['passed'],evidence_digest=evidence_hash)
    episode['knowledge_use']={'scope':library.scope,'retrieved_fact_ids':list(dict.fromkeys(used)),
        'external_verification':observed,'feedback_queued_on_failed_tests_or_low_confidence':bool(queries and (failed or confidence<0.8)),
        'weight_update_performed':False}
    return episode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,required=True);parser.add_argument('--catalog',type=Path,required=True);parser.add_argument('--scope',required=True)
    sub=parser.add_subparsers(dest='mode',required=True)
    for mode in ('ask','recall'):p=sub.add_parser(mode);p.add_argument('query')
    for mode in ('research','scheduler'):
        p=sub.add_parser(mode);p.add_argument('--max-jobs',type=int,default=4);p.add_argument('--max-rounds',type=int,default=2);p.add_argument('--max-seconds',type=float,default=10)
    p=sub.add_parser('reconcile');p.add_argument('--force',action='store_true')
    p=sub.add_parser('learn');p.add_argument('query');p.add_argument('--confidence',type=float,default=0.5);p.add_argument('--failed',action='store_true')
    p=sub.add_parser('observe');p.add_argument('--fact-id',required=True);p.add_argument('--passed',action='store_true');p.add_argument('--evidence-digest',required=True)
    p=sub.add_parser('export');p.add_argument('--out',type=Path,required=True);p.add_argument('--used-only',action='store_true')
    p=sub.add_parser('validate');p.add_argument('--rows',type=Path,required=True)
    sub.add_parser('status')
    args=parser.parse_args()
    with PersistentReferenceLibrary(args.db,args.catalog,args.scope) as library:
        if args.mode in ('ask','recall'):value=getattr(library,args.mode)(args.query)
        elif args.mode in ('research','scheduler'):value=library.research(max_jobs=args.max_jobs,max_rounds=args.max_rounds,max_seconds=args.max_seconds)
        elif args.mode=='reconcile':value=library.reconcile(force=args.force)
        elif args.mode=='learn':value=library.learn(args.query,confidence=args.confidence,verification_passed=not args.failed)
        elif args.mode=='observe':value=library.observe(args.fact_id,passed=args.passed,evidence_digest=args.evidence_digest)
        elif args.mode=='export':value=library.export(args.out,used_only=args.used_only)
        elif args.mode=='validate':
            rows=[json.loads(line) for line in args.rows.read_text(encoding='utf-8').splitlines()]
            value={'rows':len(rows),'results':[library.validate_record(row) for row in rows]}
        else:value=library.status()
        print(json.dumps(value,ensure_ascii=False))

if __name__=='__main__':main()
