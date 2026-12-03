"""Durable compact test receipt for the current implementation."""
import io
import json
import time
import unittest
from memory import HERE,digest,now
from test_memory import MemoryTests

def main():
    started=time.monotonic();log=io.StringIO()
    result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MemoryTests))
    (HERE/'tests.log').write_text(log.getvalue(),encoding='utf-8')
    receipt={'completed_utc':now(),'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'passed':result.wasSuccessful(),'seconds':time.monotonic()-started,'module_sha256':digest((HERE/'memory.py').read_bytes()),
        'test_source_sha256':digest((HERE/'test_memory.py').read_bytes()),'test_log_sha256':digest((HERE/'tests.log').read_bytes()),
        'actual_model_run_performed':False,'weight_update_performed':False}
    (HERE/'test-verification.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt))
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()
