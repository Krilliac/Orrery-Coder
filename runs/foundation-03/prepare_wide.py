from phase_a import *
import math
if __name__=="__main__":
    waitfile(D/"foundation-small-clean.stage.json",max(30,left()-160))
    source=D/"small-cpt-clean/export";dst=D/"wide-init"
    stage("wide-from-clean-small",cli("grow_dense_core","--src",source,"--dst",dst,"--width",1536,"--intermediate",4096,"--layers",20),dst/"width_growth.json",340)
    stage("wide-foundation-parity",[sys.executable,D/"width_parity.py",source,dst,D/"wide-init-parity.json"],D/"wide-init-parity.json",260)
    assert read(D/"wide-init-parity.json")["passed"]
    print("WIDE_READY",flush=True)
