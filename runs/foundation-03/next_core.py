from phase_a import *
if __name__=="__main__":
    waitfile(D/"foundation-wide.stage.json",max(60,left()-600))
    src=D/"wide-cpt/export";dst=D/"nine-core-init"
    stage("nine-core-transfer",cli("grow_dense_core","--src",src,"--dst",dst,"--width",2048,"--intermediate",5632,"--layers",24,"--seed",283),
          dst/"width_growth.json",400)
    stage("nine-core-fp32-parity",[sys.executable,D/"width_parity.py",src,dst,D/"nine-core-parity.json"],D/"nine-core-parity.json",300)
    if not read(D/"nine-core-parity.json")["passed"]:raise RuntimeError("Next core failed its transfer check")
    if read(dst/"width_growth.json")["grown_params"]["total_params"]!=1124193280:raise ValueError("Wrong 9B-family core")
    print("NEXT_CORE_INITIALIZED",flush=True)
