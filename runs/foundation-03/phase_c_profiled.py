"""Measure isolated local chat allocations between GPU training phases."""
from phase_a import *
import runpy
if __name__=="__main__":
    waitfile(D/"foundation-wide.stage.json",max(600,left()-36*60))
    profile=D/"resource-probe/profile.py"
    waitfile(profile,240)
    for label,model in [("released-dense",BASE),("released-1b",ONE),("wide-core",D/"wide-cpt/export"),("3b-control",D/"stock3b-control")]:
        out=D/"resource-probe"/("cuda-"+label+".json")
        stage("resources-"+label,[sys.executable,"-u",profile,"--model",model,"--label",label,"--device","cuda","--out",out],out,180)
    print("RESOURCES_MEASURED",flush=True)
    runpy.run_path(str(D/"phase_c_timed.py"),run_name="__main__")
