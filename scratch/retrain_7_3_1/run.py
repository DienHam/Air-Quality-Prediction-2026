"""Retrain the 11 configs of report table 7.3.1 (24 h window, seed 42). Train/valid only; resumable."""
import subprocess, sys, os, time, ctypes
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
C=[("lstm","lr5e-4",dict(lr=5e-4)),("lstm","dropout0",dict(dropout=0.0)),
("lstm","combined",{"dropout":0.0,"lr":5e-4,"weight-decay":1e-3,"epochs":100,"patience":15}),
("lstm","hidden64",{}),("lstm","wd1e-3",{"weight-decay":1e-3}),
("gru","dropout0",dict(dropout=0.0)),("gru","lr7e-4",dict(lr=7e-4)),("gru","wd7e-4",{"weight-decay":7e-4}),
("gru","hidden32",{"hidden-dim":32}),("gru","lr3e-4",dict(lr=3e-4)),("gru","dropout005",dict(dropout=0.05))]
D={"hidden-dim":64,"dropout":0.2,"lr":1e-3,"weight-decay":1e-4,"batch-size":64,"grad-clip-norm":1.0,"num-layers":2,"epochs":40,"patience":8,"seed":42}
class M(ctypes.Structure):
    _fields_=[("l",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(x,ctypes.c_ulonglong) for x in("tp","ap","tpf","apf","tv","av","ae")]
def free():
    m=M();m.l=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.ap/2**30
L=Lock()
def go(c):
    a,n,o=c;k=f"{a}_{n}";md=f"models/retrain_7_3_1/{k}";od=f"reports/models/retrain_7_3_1/{k}"
    if os.path.exists(od+"/run_metadata.json"):print("skip",k,flush=True);return 0
    with L:
        while free()<1.1:time.sleep(5)
        cmd=[sys.executable,"scripts/train_sequence.py","--dataset","mixed_six","--models",a,"--seq-len","24","--window-mode","causal_ffill","--max-ffill-gap","2","--pm25-input-source","openaq","--feature-set","all","--split-dir","data_test_v2","--train-valid-only","--models-dir",md,"--out-dir",od]
        for x,y in{**D,**o}.items():cmd+=["--"+x,str(y)]
        t=time.time();f=open(f"scratch/retrain_7_3_1/{k}.log","w",encoding="utf-8")
        p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,"OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4","PYTHONIOENCODING":"utf-8"})
        time.sleep(15)
    r=p.wait();print(k,"exit",r,f"{time.time()-t:.0f}s",f"free {free():.1f}GB",flush=True);return r
with ThreadPoolExecutor(3) as e:R=list(e.map(go,C))
print("done, failed:",sum(r!=0 for r in R))
