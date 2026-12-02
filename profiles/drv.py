"""Driver: runs orrery.train_lm.main unchanged, with instrumentation injected from outside the repo.
env: PROF=1 -> torch.profiler (wait/warmup/active steps via PROF_WAIT, PROF_ACTIVE), PROF_OUT dir; MARKS step marks always."""
import os, sys, time, atexit
import torch
import orrery.train_lm as T
steps = None
state = {"n": 0, "prof": None}
def wrap(opt):
    orig_step = opt.step
    orig_zero = opt.zero_grad
    def zero(*a, **k):
        if state["n"] == 0:
            torch.cuda.reset_peak_memory_stats()
        return orig_zero(*a, **k)
    def step(*a, **k):
        with torch.profiler.record_function("optimizer_step"):
            r = orig_step(*a, **k)
        state["n"] += 1
        n = state["n"]
        if n in (1, 10, 50) or n % 100 == 0:
            torch.cuda.synchronize()
        if n in (1, 10, 50, 100, 200, 300) or n == int(os.environ.get("TOTAL", "0")):
            print(f"MARK step={n} t={time.time():.3f} local={time.strftime('%Y/%m/%d %H:%M:%S')} "
                  f"peak_alloc_MiB={torch.cuda.max_memory_allocated()/2**20:.0f} peak_reserved_MiB={torch.cuda.max_memory_reserved()/2**20:.0f}", flush=True)
        p = state["prof"]
        if p is not None:
            p.step()
        return r
    opt.step = step
    opt.zero_grad = zero
    return opt
_b = T.build_fused_adamw_with_sparse_engram
T.build_fused_adamw_with_sparse_engram = lambda *a, **k: wrap(_b(*a, **k))
_f = T.HybridMuonAdamW.from_model
T.HybridMuonAdamW.from_model = classmethod(lambda cls, *a, **k: wrap(_f(*a, **k)))
if os.environ.get("PROF") == "1":
    from torch.profiler import profile, schedule, ProfilerActivity
    out = os.environ["PROF_OUT"]; os.makedirs(out, exist_ok=True)
    wait = int(os.environ.get("PROF_WAIT", "60")); act = int(os.environ.get("PROF_ACTIVE", "20"))
    def done(p):
        p.export_chrome_trace(os.path.join(out, "trace.json"))
        ka = p.key_averages()
        import pickle
        rows = [(e.key, e.count, e.self_device_time_total, e.device_time_total, e.self_cpu_time_total, e.cpu_time_total, str(e.device_type)) for e in ka]
        pickle.dump(rows, open(os.path.join(out, "keyavg.pkl"), "wb"))
        open(os.path.join(out, "keyavg.txt"), "w").write(ka.table(sort_by="self_device_time_total", row_limit=60, max_name_column_width=90))
        print("PROFILER DONE", flush=True)
    state["prof"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            schedule=schedule(wait=wait, warmup=3, active=act, repeat=1),
                            on_trace_ready=done, record_shapes=False, with_stack=False)
    state["prof"].start()
T.main(sys.argv[1:])
