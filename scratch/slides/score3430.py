"""Score saved LSTM seq48 / GRU seq72 (dropout 0, seed 42) on all 3,430 shared test hours. No training.
Main method: when the full window is broken by a gap, feed the unbroken history up to t (>=24 h).
Cross-check: keep the full window, fill gaps from the past (pm25_observed=0 there)."""
import sys, json, pickle
from pathlib import Path
R=Path.cwd(); sys.path.insert(0,str(R/"scripts"))
import numpy as np, pandas as pd, torch, joblib
import seq_data as sd
from seq_models import build_sequence_model
torch.set_num_threads(4)
G=[]; orig=sd._build_station_windows
def spy(**k):
    G.append((k["g"],k["feature_cols"],k["station_idx_val"],k["max_ffill_gap"])); return orig(**k)
sd._build_station_windows=spy
B=dict(dataset_mode="mixed_six",seq_len=24,window_mode="causal_ffill",max_ffill_gap=2,split_dir=R/"data_test_v2",feature_set="all",pm25_input_source="openaq",include_test_split=True)
p=sd.load_sequence_dataset(**B)
U="datetime64[us, UTC]"; utc=lambda s:pd.to_datetime(s,utc=True).astype(U)
F={}
for g,cols,si,gap in G:
    g=g.sort_values("hour"); g=g.set_index("hour").reindex(pd.date_range(g.hour.min(),g.hour.max(),freq="h"))
    obs=g.pm25_input_clean.notna()
    g["pm25_seq"]=g.pm25_input_clean.ffill(limit=gap); g["pm25_observed"]=obs.astype("float32")
    f=g[cols].astype("float32"); ok=f.notna().all(axis=1).to_numpy()
    run=np.zeros(len(ok),int)
    for i,o in enumerate(ok): run[i]=(run[i-1]+1 if i else 1) if o else 0
    F[int(g.location_id.dropna().iloc[0])]=(pd.Series(np.arange(len(g)),index=utc(pd.Series(g.index)).values),f.to_numpy(),f.ffill().bfill(limit=0 or None).to_numpy() if False else f.ffill().to_numpy(),run,si)
main=pd.read_parquet("scratch/slides/main3.parquet"); main["th"]=utc(main.target_hour)
assert len(main)==3430
va=p.valid.meta.copy(); va["y"]=p.valid.y; va["b0"]=p.valid.b0; va=va[va.pm25_source_next=="openaq"].copy(); va["th"]=utc(va.target_hour)
def score(D,m,sc,L):
    idx=[];ln=[]
    for lid,th in zip(D.location_id,D.th):
        s,f,ff,run,si=F[int(lid)]; i=int(s[(th-pd.Timedelta("1h")).to_datetime64()]); idx.append((int(lid),i)); ln.append(min(L,run[i]))
    ln=np.array(ln); assert ln.min()>=24
    def go(l,filled):
        o=np.empty(len(idx),"float32"); st=np.array([F[a][4] for a,_ in idx])
        for n in np.unique(l):
            w=np.where(l==n)[0]
            X=np.stack([F[idx[j][0]][2 if filled else 1][idx[j][1]-n+1:idx[j][1]+1] for j in w]); assert np.isfinite(X).all()
            b=X[:,-1,0].copy(); Xs=sc.transform(X.reshape(-1,X.shape[2])).reshape(X.shape).astype("float32")
            with torch.no_grad():
                for k in range(0,len(w),512):
                    s_=slice(k,k+512); o[w[s_]]=np.maximum(0,m(torch.tensor(Xs[s_]),torch.tensor(st[w[s_]]),torch.tensor(b[s_])).numpy().ravel())
        return o
    return go(ln,False),go(np.full(len(idx),L),True),ln
def met(d,c):
    e=d[c]-d.y; b=(d.b0-d.y).abs().mean(); return f"n={len(d)} B0={b:.4f} MAE={e.abs().mean():.4f} RMSE={(e**2).mean()**.5:.4f} skill={100*(1-e.abs().mean()/b):.2f}%"
names={4946813:"DHBK",4946812:"Nhan Chinh",6123215:"OceanPark"}
for n,L,d,ck in(("LSTM",48,"lstm_tuning_seq48","v4_lstm_mixed_six.pt"),("GRU",72,"gru_tuning_seq72","v4_gru_mixed_six.pt")):
    q=R/"models"/d/"dropout/dropout000"; c=torch.load(q/ck,map_location="cpu")
    m=build_sequence_model(arch=c["arch"],seq_len=L,n_features=20,n_stations=len(p.station_ids),hidden_dim=c["hidden_dim"],num_layers=c["num_layers"],station_emb_dim=c["station_emb_dim"],dropout=c["dropout"],residual_from_b0=c["residual_from_b0"]); m.load_state_dict(c["state_dict"]); m.eval()
    sc=joblib.load(q/f"scaler_mixed_six_seq{L}.pkl"); sc=sc.get("scaler",sc) if isinstance(sc,dict) else sc
    for tag,D in(("VALID",va),("TEST",main)):
        a,b,ln=score(D,m,sc,L); D[n]=a; D[n+"_fill"]=b; D[n+"_len"]=ln; s=ln<L
        print(f"\n{n} {tag}: short history {s.sum()} rows, median length {np.median(ln[s])}")
        for t,x in(("all",D),("full window",D[~s]),("short only",D[s])): print(f"  {t:12s} unbroken: {met(x,n)} | filled: {met(x,n+'_fill').split('MAE')[1]}")
    old=pd.read_parquet("scratch/slides/lstm_gru_common.parquet"); old["th"]=utc(old.target_hour); j=old.merge(main,on=["location_id","th"],suffixes=("_o",""))
    print("  match with saved predictions on",len(j),"rows, max diff",float((j["V4_"+n]-j[n]).abs().max()))
print("\nboth full:",((main.LSTM_len==48)&(main.GRU_len==72)).sum())
for l,x in main.groupby("location_id"): print(names[l],*(f"{n}: {met(x,n)}" for n in("LSTM","GRU")),sep="\n   ")
main.drop(columns="th").to_parquet("scratch/slides/best_configs_3430.parquet",index=False)
