"""Frozen narrow docs-argument compatibility; never alters the generated query."""
from pathlib import Path
import sys
import copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import FactLibrary,memory,module,rows,W

C=Path(__file__).resolve().parent


def normalize(args):
    """Strip only valid final metadata from docs; all other arguments stay strict."""
    if not isinstance(args,dict)or not isinstance(args.get('query'),str)or not 1<=len(args['query'])<=300:return args,False,'invalid_or_unbounded_query'
    extras=set(args)-{'query'}
    if not extras:return args,False,'already_strict'
    if not extras<={'confidence','status'}:return args,False,'unapproved_extra_key'
    if 'confidence'in args and args['confidence']not in('low','medium','high'):return args,False,'invalid_confidence'
    if 'status'in args and args['status']!='complete':return args,False,'invalid_status'
    return {'query':args['query']},True,'stripped_only_valid_final_metadata'


class Library(FactLibrary):
    def __init__(self,scope,compatible=False):
        self.scope=scope;self.compatible=compatible
        self.lib=memory().PersistentReferenceLibrary(C/'runtime'/(scope+'.sqlite'),C/'projects'/scope/'catalog.json',scope)
        self.records=rows(C/'projects'/scope/'verified.jsonl')
        self.ranker=module('compatibility_frozen_ranker',W/'repair-round09/retrieval/query.py')
    def lookup(self,args):
        original=copy.deepcopy(args);dispatched,changed,reason=normalize(args)if self.compatible else(args,False,'strict_dispatch')
        receipt=super().lookup(dispatched)
        assert args==original
        receipt['client_protocol']={'compatibility_enabled':self.compatible,'normalization_used':changed,'reason':reason,'original_generated_args':original,
          'dispatched_args':copy.deepcopy(dispatched),'query_preserved_verbatim':not isinstance(args,dict)or not isinstance(dispatched,dict)or args.get('query')==dispatched.get('query'),
          'host_query_filling':False,'answer_fallback':False}
        return receipt
