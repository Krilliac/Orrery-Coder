from phase_a import *
if __name__=="__main__":
    waitfile(D/"resources-3b-control.stage.json",420)
    out=D/"wide-cpt"
    first=read(out/"latest.json")
    state=out/first["path"];run=read(state.parent/"run.json")
    assert first["step"]==907 and state.is_file()
    args=run["argv"]+["--allow-epochs","--resume-state",str(state)]
    if not (D/"wide-resume-plan.json").exists():write(D/"wide-resume-plan.json",{"step":first["step"],"state":str(state),
        "reason":"The planned 1.55 passes reached the native one-epoch guard. Continue from the saved optimizer, RNG and sampler state with explicit epoch permission.",
        "original_start":run["created_utc"],"initial_args":run["argv"],"resumed_args":args})
    stage("foundation-wide",cli("train_lm",*args),out/"export/config.json",min(1500,left()-65*60))
    print("WIDE_FOUNDATION_READY",flush=True)
