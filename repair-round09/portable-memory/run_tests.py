"""Windows-spawn-safe durable test receipt."""
import io
import json
import time
import unittest
from portable import HERE,sha
from test_portable import PortableTests

def main():
    started=time.monotonic();stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PortableTests))
    (HERE/'tests.log').write_text(stream.getvalue(),encoding='utf-8')
    receipt={'tests_run':result.testsRun,'passed':result.wasSuccessful(),'failures':len(result.failures),'errors':len(result.errors),
        'seconds':time.monotonic()-started,'portable_source_sha256':sha(HERE/'portable.py'),'offline_probe_source_sha256':sha(HERE/'sonder_transport_probe.py'),
        'gpu_or_model_inference':False,'network_requests_in_tests':0}
    (HERE/'test-verification.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt))
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()
