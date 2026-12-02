from phase_a import *
if __name__=="__main__":
    for k,p in [("released-dense",BASE),("released-1b",ONE),("wide-core",D/"wide-control"),("3b-control",D/"stock3b-control")]:
        out=D/"resource-probe"/("cuda-"+k+".json")
        stage("resources-"+k,[sys.executable,"-u",D/"resource-probe/profile.py","--model",p,"--label",k,"--device","cuda","--out",out],out,180)
    print("RESOURCE_PROBES_READY",flush=True)
