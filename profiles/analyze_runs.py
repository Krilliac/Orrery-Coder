import re,sys,glob,os,datetime as dt
N=213953536; L=16; d=1024
def parse(name):
    D=name; log=open(f"{D}/log.txt",errors="ignore").read()
    steps={int(m[0]):(int(m[1].replace(",","")),float(m[2])) for m in re.findall(r"^step\s+(\d+)/\d+ .*?tok=([\d,]+) \|.*?\| ([\d.]+)s$",log,re.M)}
    marks=re.findall(r"MARK step=(\d+) t=([\d.]+) local=(\S+ \S+) peak_alloc_MiB=(\d+) peak_reserved_MiB=(\d+)",log)
    seq=int(re.search(r"seq=(\d+)",log).group(1))
    ks=sorted(steps); a=50 if 50 in steps else ks[len(ks)//4]; b=ks[-1]
    # steps[k]=(tokens, train_seconds at log time)
    tps=(steps[b][0]-steps[a][0])/(steps[b][1]-steps[a][1])
    import statistics
    iv=[(steps[k2][0]-steps[k1][0])/(steps[k2][1]-steps[k1][1]) for k1,k2 in zip(ks,ks[1:]) if k1>=a]
    med=statistics.median(iv); p90=sorted(iv)[int(len(iv)*0.9)]
    pk=marks[-1]; 
    # gpu util between MARK step50 and last mark
    t={int(m[0]):m[2] for m in marks}
    util=mem=None
    try:
        t0=dt.datetime.strptime(t[50],"%Y/%m/%d %H:%M:%S"); t1=dt.datetime.strptime(marks[-1][2],"%Y/%m/%d %H:%M:%S")
        us=[];ms=[];pw=[]
        for l in open(f"{D}/gpu.csv"):
            p=[x.strip() for x in l.split(",")]
            ts=dt.datetime.strptime(p[0].split(".")[0],"%Y/%m/%d %H:%M:%S")
            if t0<=ts<=t1-dt.timedelta(seconds=2): us.append(float(p[1].split()[0])); ms.append(float(p[2].split()[0])); pw.append(float(p[3].split()[0]))
        util=sum(us)/len(us); mem=max(ms); pwr=sum(pw)/len(pw)
    except Exception as e: pwr=None
    fl=6*N+12*L*d*seq
    mfu=lambda peak: med*fl/peak/1e12*100
    print(f"{D:14s} steps {a}->{b}  tok/s_mean={tps:,.0f} median10={med:,.0f} p90={p90:,.0f}  peak_alloc={pk[3]}MiB reserved={pk[4]}MiB smi_max={mem} util={util and round(util,1)}% power={pwr and round(pwr)}W  MFU@87.9={mfu(87.9):.1f}% MFU@175.8={mfu(175.8):.1f}%")
for n in sys.argv[1:]:
    try: parse(n)
    except Exception as e: print(n,"ERR",e)
