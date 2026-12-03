"""Offline stdlib discovery: source-attested docs and strictly bounded WASI probes."""
from __future__ import annotations
from pathlib import Path
import argparse,ast,hashlib,importlib,importlib.util,inspect,json,math,os,re,sys,sysconfig,time

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/"knowledge"))
from memory import PersistentReferenceLibrary,packed,digest,sensitive,ORRERY

MODULES={"bisect","statistics","itertools","heapq"}
FUNCTIONS={
 "bisect.bisect_left":(2,4,None),"bisect.bisect_right":(2,4,None),
 "statistics.mean":(1,1,None),"statistics.median":(1,1,None),"statistics.median_low":(1,1,None),"statistics.median_high":(1,1,None),
 "statistics.pvariance":(1,1,None),"statistics.variance":(1,1,None),"statistics.pstdev":(1,1,None),"statistics.stdev":(1,1,None),
 "heapq.nlargest":(2,2,None),"heapq.nsmallest":(2,2,None),
 "itertools.islice":(2,4,"list"),"itertools.chain":(1,4,"list"),"itertools.accumulate":(1,1,"list")}

def file_sha(path):
 with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
def save(path,value):
 temporary=path.with_name(path.name+".new");temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n",encoding="utf8");temporary.replace(path)
def state_path(path):
 if Path(path).is_symlink() or Path(path).absolute().parent.resolve() != Path(path).resolve().parent:
  raise ValueError("Discovery state must stay inside the selected project")
 value=Path(path).resolve()
 if value.name != "discovery" or not (value.parent / "restore-verification.json").is_file():
  raise ValueError("Discovery requires a dedicated subdirectory in an initialized project")
 return value
def initialize(path,scope="orrery-offline-discovery",modules=None):
 root=state_path(path);root.mkdir(parents=True,exist_ok=True)
 if (root/"policy.json").exists():raise FileExistsError("Owner policy already exists")
 chosen=sorted(set(modules or MODULES))
 if not chosen or set(chosen)-MODULES:raise ValueError("Only explicitly approved stdlib modules may be registered")
 policy={"schema":"orrery-offline-discovery-policy-v1","scope":scope,"modules":chosen,"revision":"owner-v1","max_records":24,"max_probe_records":16,"probe_functions":[name for name in sorted(FUNCTIONS) if name.split('.')[0] in chosen]}
 save(root/"policy.json",policy);save(root/"index.json",{"records":[]});(root/"records").mkdir(exist_ok=True)
 save(root/"catalog.json",{"schema":"orrery-local-knowledge-v1","scope":scope,"sources":[],"probes":{}})
 return policy

def literal(node,depth=0,counter=None):
 counter=counter if counter is not None else [0];counter[0]+=1
 if depth>2 or counter[0]>64:raise ValueError("Literal nesting/size limit")
 if isinstance(node,ast.Constant):
  value=node.value
  if value is None or type(value)is bool:return value
  if type(value)in(int,float) and math.isfinite(value) and abs(value)<=1000000:return value
  if type(value)is str and len(value)<=16 and re.fullmatch(r"[A-Za-z ._-]*",value) and not sensitive(value):return value
  raise ValueError("Only bounded benign literal values are allowed")
 if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)) and isinstance(node.operand,ast.Constant) and type(node.operand.value)in(int,float):
  value=literal(node.operand,depth,counter);return -value if isinstance(node.op,ast.USub) else value
 if isinstance(node,(ast.List,ast.Tuple)) and len(node.elts)<=32:
  values=[literal(item,depth+1,counter) for item in node.elts];return values if isinstance(node,ast.List) else tuple(values)
 raise ValueError("Probe arguments must be pure literals; calls/operators/subscripts are forbidden")

def parse_probe(text,policy):
 if not isinstance(text,str) or not 1<=len(text)<=240 or sensitive(text):raise ValueError("Bounded benign probe required")
 tree=ast.parse(text,mode="eval");call=tree.body
 if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Attribute) or not isinstance(call.func.value,ast.Name) or call.keywords:raise ValueError("Use approved module.function(literal arguments) only")
 module,name=call.func.value.id,call.func.attr;qualified=module+"."+name
 if module not in policy["modules"] or qualified not in policy["probe_functions"] or qualified not in FUNCTIONS:raise ValueError("Function is not owner approved for probes")
 low,high,wrapper=FUNCTIONS[qualified]
 if not low<=len(call.args)<=high:raise ValueError("Argument count not approved")
 counter=[0];args=[literal(node,counter=counter) for node in call.args]
 if module=="heapq" and (type(args[0])is not int or not 0<=args[0]<=16):raise ValueError("heapq result bound is0..16")
 if qualified=="itertools.islice" and any(value is not None and (type(value)is not int or not 0<=value<=32) for value in args[1:]):raise ValueError("islice bounds must be0..32")
 canonical=qualified+"("+", ".join(repr(a) for a in args)+")"
 if len(canonical)>240:raise ValueError("Canonical probe exceeds240 characters")
 expression="__import__("+repr(module)+")."+name+"("+", ".join(repr(a) for a in args)+")"
 if wrapper:expression=wrapper+"("+expression+")"
 return module,name,canonical,expression

class DiscoveryReferenceLibrary(PersistentReferenceLibrary):
 def __init__(self,state):
  self.root=state_path(state);self.policy=json.loads((self.root/"policy.json").read_text(encoding="utf8"))
  if (self.root/"records").is_symlink() or not (self.root/"records").resolve().is_relative_to(self.root):raise ValueError("Provider records directory must remain local")
  if self.policy.get("schema")!="orrery-offline-discovery-policy-v1" or not set(self.policy["modules"])<=MODULES or not set(self.policy["probe_functions"])<=FUNCTIONS.keys():raise ValueError("Invalid owner policy")
  if not 1<=self.policy["max_records"]<=32 or not 1<=self.policy["max_probe_records"]<=16:raise ValueError("Policy budget outside supported bounds")
  self.registry=json.loads((self.root/"index.json").read_text(encoding="utf8"))["records"]
  if len(self.registry)>32:raise ValueError("Registry budget exceeded")
  self.runtime_hash=None;self.content_hashes={}
  super().__init__(self.root/"memory.sqlite",self.root/"catalog.json",self.policy["scope"])
  self._refresh()
 def _module(self,name):
  if name not in self.policy["modules"] or name not in MODULES:raise ValueError("Module is not owner registered")
  spec=importlib.util.find_spec(name);stdlib=Path(sysconfig.get_path("stdlib")).resolve()
  if spec is None or (spec.origin not in ("built-in","frozen") and (not spec.origin or not Path(spec.origin).resolve().is_relative_to(stdlib))):raise ValueError("Module spec is not installed stdlib")
  module=importlib.import_module(name)
  origin=getattr(module,"__file__",None)
  if origin and not Path(origin).resolve().is_relative_to(Path(sysconfig.get_path("stdlib")).resolve()):raise ValueError("Registered module is not installed stdlib")
  return module
 def _attest(self,module,name,kind):
  obj=self._module(module);symbol=getattr(obj,name,None) if name else obj
  if name and (not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*",name) or symbol is None):raise ValueError("No public symbol found")
  doc=inspect.getdoc(symbol) or "";origin=getattr(obj,"__file__",None)
  implementation_module=inspect.getmodule(symbol);implementation_origin=getattr(implementation_module,"__file__",None)
  stdlib=Path(sysconfig.get_path("stdlib")).resolve()
  if implementation_origin and not Path(implementation_origin).resolve().is_relative_to(stdlib):raise ValueError("Symbol implementation is outside installed stdlib")
  def content(path):
   key=str(Path(path).resolve())
   if key not in self.content_hashes:self.content_hashes[key]=file_sha(path)
   return self.content_hashes[key]
  # Built-in extension symbols have no module file; bind those to the interpreter
  # executable and, on Windows, its Python DLL as well as docs and version.
  runtime_files={"executable":content(sys.executable)}
  dll=Path(sys.base_prefix)/(sysconfig.get_config_var("LDLIBRARY") or "")
  if dll.is_file():runtime_files["python_library"]=content(dll)
  attestation={"kind":kind,"module":module,"symbol":name,"implementation":sys.implementation.name,"python":sys.version.split()[0],"doc_sha256":digest(doc),"module_content_sha256":content(origin) if origin else digest((obj.__doc__ or "")+sys.version),"implementation_module":getattr(implementation_module,"__name__",None),"implementation_content_sha256":content(implementation_origin) if implementation_origin else digest(packed(runtime_files)),"interpreter_content":runtime_files,"policy_sha256":digest(packed(self.policy))}
  if kind=="wasi_probe":attestation["guest_runtime_sha256"]=self._runtime_fingerprint()
  return doc,attestation,digest(packed(attestation))
 def _runtime_fingerprint(self):
  if self.runtime_hash:return self.runtime_hash
  import importlib.metadata
  assets=ORRERY.parent/"eval/wasm";sys.path.append(str(assets/"runtime-env/Lib/site-packages"))
  from orrery.wasm_python_eval import RUNTIME_FILES,WASMTIME_VERSION
  if importlib.metadata.version("wasmtime")!=WASMTIME_VERSION:raise ValueError("Pinned Wasmtime version mismatch")
  actual={name:file_sha(assets/"runtime"/name) for name in RUNTIME_FILES}
  if actual!=RUNTIME_FILES:raise ValueError("Pinned WASI runtime content changed")
  self.runtime_hash=digest(packed({"files":actual,"wasmtime":WASMTIME_VERSION}));return self.runtime_hash
 def _catalog_write(self):
  sources=[];probes={}
  for item in self.registry:
   if not item.get("active"):continue
   identifier=item["id"];sources.append({"id":identifier,"path":"records/"+identifier+".json","kind":"fact_notes","trusted":True,"fact_ids":["answer"],"revision":item["fingerprint"],"tag":"discovered_"+item["kind"]})
   if item["kind"]=="wasi_probe":
    _,_,_,expression=parse_probe(item["canonical"],self.policy);probes[identifier]={"kind":"wasi_expression","expression":expression}
  save(self.root/"catalog.json",{"schema":"orrery-local-knowledge-v1","scope":self.scope,"sources":sources,"probes":probes});save(self.root/"index.json",{"records":self.registry})
 def _refresh(self):
  changed=False;self.runtime_hash=None;self.content_hashes={}
  for item in self.registry:
   try:
    if item["kind"]=="wasi_probe":parse_probe(item["canonical"],self.policy)
    _,_,fingerprint=self._attest(item["module"],item["symbol"],item["kind"])
    note_path=self.root/"records"/(item["id"]+".json")
    if not re.fullmatch(r"discovery-[0-9a-f]{20}",item["id"]) or note_path.is_symlink() or file_sha(note_path)!=item.get("note_sha256"):fingerprint=None
   except (ValueError,OSError,ImportError,AttributeError):fingerprint=None
   if item.get("active") and fingerprint!=item["fingerprint"]:item["active"]=False;changed=True
  self._catalog_write()
  if changed:self.reconcile(force=True)
 def _docs(self,query):
  text=query.removeprefix("docs:").strip();qualified=re.findall(r"\b([A-Za-z][A-Za-z0-9_]*)\.([A-Za-z][A-Za-z0-9_]*)\b",text)
  if qualified:
   if len(set(qualified))!=1:raise ValueError("One stdlib symbol per query")
   module,name=qualified[0];self._attest(module,name,"stdlib_doc");return module,name
  words=set(re.findall(r"[a-z_]+",text.lower()))-{"what","does","how","the","a","an","in","of","to","python","docs"};matches=[]
  for module in self.policy["modules"]:
   obj=self._module(module)
   for name,value in list(sorted(vars(obj).items()))[:256]:
    if name.startswith("_") or not (inspect.isroutine(value) or inspect.isclass(value)):continue
    doc=inspect.getdoc(value) or "";tokens=set(re.findall(r"[a-z_]+",name.lower()+" "+doc[:1200].lower()));score=2 if text==name else len(words&tokens)/max(1,len(words))
    if score>=.6:matches.append((score,module,name))
  matches.sort(key=lambda item:(-item[0],item[1],item[2]))
  if not matches or len(matches)>1 and matches[0][0]==matches[1][0]:raise ValueError("No unique supported stdlib symbol; qualify module.symbol")
  return matches[0][1:]
 def _run_probe(self,expression):
  # The inherited verifier creates the already pinned, capability-limited guest.
  if self._judge is None:self._probe({"kind":"wasi_expression","expression":"0"},0)
  source="import json\ndef discovered():\n    return "+expression+"\n"
  test="v=discovered()\ns=json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)\nassert len(s)<=400\nprint('DISCOVERY_VALUE:'+s)"
  results=[self._judge.check(source,[test]) for _ in range(2)]
  values=[]
  for result in results:
   if not result["passed"]:raise ValueError("Probe failed or exceeded guest limits; no fact saved")
   lines=[line[len("DISCOVERY_VALUE:"):] for line in result.get("output","").splitlines() if line.startswith("DISCOVERY_VALUE:")]
   if len(lines)!=1:raise ValueError("Probe output framing failed")
   values.append(json.loads(lines[0]))
  if packed(values[0])!=packed(values[1]):raise ValueError("Repeated independent guest outputs disagree")
  evidence={"kind":"wasi_probe","repeat_count":2,"outputs_match":True,"engine":"pinned CPython3.12 WASI","program_sha256":digest(source),"test_sha256":digest(test),"output_sha256":digest(packed(values[0])),"fuel_used":[r.get("fuel_used") for r in results]}
  return values[0],evidence
 def lookup(self,args):
  if not isinstance(args,dict) or set(args)!={"query"} or not isinstance(args.get("query"),str) or not 1<=len(args["query"])<=240 or sensitive(args["query"]):return self._receipt(status="unsupported",stderr="Use one bounded benign stdlib docs/probe query.")
  query=args["query"]
  try:
   self._refresh();kind="wasi_probe" if query.startswith("probe:") else "stdlib_doc"
   if kind=="wasi_probe":module,name,canonical,expression=parse_probe(query[6:].strip(),self.policy)
   else:module,name=self._docs(query);canonical=module+"."+name;expression=None
   doc,attestation,fingerprint=self._attest(module,name,kind);identifier="discovery-"+digest(kind+":"+canonical)[:20]
   existing=next((r for r in self.registry if r["id"]==identifier),None)
   question=("Probe: "+canonical if kind=="wasi_probe" else "Documentation: "+canonical)+" record_"+digest(kind+":"+canonical)[:16]
   if len(question)>300:raise ValueError("Canonical question exceeds memory limit")
   if not existing or not existing.get("active"):
    if not existing and len(self.registry)>=self.policy["max_records"]:raise ValueError("Owner discovery record budget exhausted")
    if kind=="wasi_probe" and not existing and sum(r["kind"]==kind for r in self.registry)>=self.policy["max_probe_records"]:raise ValueError("Owner probe record budget exhausted")
    if kind=="wasi_probe":value,evidence=self._run_probe(expression)
    else:
     if not doc:raise ValueError("Installed symbol has no docstring")
     value=doc[:320];evidence={"kind":"stdlib_doc","source":"installed stdlib introspection","excerpt":value,"full_doc_sha256":digest(doc)}
    excerpt=packed({"attestation":attestation,"evidence":evidence})
    if len(excerpt)>1200:excerpt=packed({"attestation":attestation,"evidence_sha256":digest(packed(evidence)),"kind":kind})
    note={"provenance":"Generated only from owner-approved installed stdlib or repeated pinned guest observation","facts":[{"id":"answer","question":question,"value":value,"excerpt":excerpt,"probe_id":identifier if kind=="wasi_probe" else None}]}
    save(self.root/"records"/(identifier+".json"),note)
    item={"id":identifier,"kind":kind,"module":module,"symbol":name,"canonical":canonical,"fingerprint":fingerprint,"active":True,"question":question,"attestation":attestation,"evidence":evidence,"note_sha256":file_sha(self.root/"records"/(identifier+".json"))}
    if existing:self.registry[self.registry.index(existing)]=item
    else:self.registry.append(item)
    self._catalog_write()
   receipt=super().lookup({"query":question})
   receipt["discovery"]={"kind":kind,"symbol":canonical if kind=="stdlib_doc" else module+"."+name,"record_id":identifier,"source_fingerprint":fingerprint,"newly_generated":not existing or not existing.get("active"),"source_attestation":attestation,"claims_supplied_by_model":False}
   return receipt
  except (ValueError,SyntaxError,RecursionError,ImportError,OSError,RuntimeError,TypeError,KeyError) as error:
   return self._receipt(status="unsupported",stderr=str(error)[:240],discovery={"fact_saved":False,"host_model_expression_execution":False})
 def recall(self,query):return self.lookup({"query":query})
 def export(self,path,*,used_only=False):self._refresh();return super().export(path,used_only=used_only)
 def validate_record(self,row):self._refresh();return super().validate_record(row)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--state",type=Path,default=HERE/"state");sub=p.add_subparsers(dest="mode",required=True)
 init=sub.add_parser("init");init.add_argument("--scope",default="orrery-offline-discovery");init.add_argument("--modules",default="bisect,statistics,itertools,heapq")
 for command in ("ask","recall"):sub.add_parser(command).add_argument("query")
 sub.add_parser("status");sub.add_parser("export").add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 if a.mode=="init":value=initialize(a.state,a.scope,a.modules.split(','))
 else:
  with DiscoveryReferenceLibrary(a.state) as library:
   if a.mode in ("ask","recall"):value=library.lookup({"query":a.query})
   elif a.mode=="export":
    out=Path(a.out).resolve()
    if not out.is_relative_to(HERE.resolve()):raise ValueError("Export must stay below discovery/")
    value=library.export(out)
   else:value=library.status()
 print(json.dumps(value,ensure_ascii=False))
if __name__=="__main__":main()
