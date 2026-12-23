"""Score the retrained 7.3.1 models, and the original checkpoints, on valid, the 3,880 test rows and the 3,430 shared hours."""
import sys,pickle,warnings
from pathlib import Path
R=Path.cwd();sys.path.insert(0,str(R/"scripts"));warnings.filterwarnings("ignore")
import numpy as np,pandas as pd,torch
from seq_data import load_sequence_dataset
from seq_models import build_sequence_model
from train_sequence import _make_loader,_predict
torch.set_num_threads(6)
p=load_sequence_dataset(dataset_mode="mixed_six",seq_len=24,window_mode="causal_ffill",max_ffill_gap=2,split_dir=R/"data_test_v2",feature_set="all",pm25_input_source="openaq",include_test_split=True)
U="datetime64[us, UTC]";main=pd.read_parquet("scratch/slides/main3.parquet");main["th"]=pd.to_datetime(main.target_hour,utc=True).astype(U)
T=p.test.meta[["location_id","station_name","target_hour"]].copy();T["y"]=p.test.y;T["b0"]=p.test.b0;T["th"]=pd.to_datetime(T.target_hour,utc=True).astype(U)
oq=(p.test.meta.pm25_source_next=="openaq").to_numpy();vq=(p.valid.meta.pm25_source_next=="openaq").to_numpy()
key=pd.MultiIndex.from_frame(main[["location_id","th"]]);sh=pd.MultiIndex.from_frame(T[["location_id","th"]]).isin(key);assert sh.sum()==3430 and oq.sum()==3880
V="models/lstm_tuning_valid_only/";G="models/gru_tuning_seq24/"
old={"lstm_lr5e-4":V+"lr_5e-4","lstm_dropout0":V+"dropout_0","lstm_combined":"models/lstm_combination_sweeps/best_per_sweep/seed_42","lstm_hidden64":V+"hidden_64","lstm_wd1e-3":V+"wd_1e-3","gru_dropout0":G+"dropout/dropout000","gru_lr7e-4":G+"learning_rate/lr_7e-4","gru_wd7e-4":G+"weight_decay/wd_7e-4","gru_hidden32":G+"hidden_dim/hidden32","gru_lr3e-4":G+"learning_rate/lr_3e-4","gru_dropout005":G+"dropout/dropout005"}
mae=lambda a,b:float(np.abs(a-b).mean());rows=[]
for k,o in old.items():
    a=k.split("_")[0]
    for tag,d in(("new","models/retrain_7_3_1/"+k),("old",o)):
        f=Path(d)/f"v4_{a}_mixed_six.pt"
        if not f.exists():print("missing",f);continue
        c=torch.load(f,map_location="cpu");m=build_sequence_model(arch=a,seq_len=24,n_features=20,n_stations=len(p.station_ids),hidden_dim=c["hidden_dim"],num_layers=c["num_layers"],station_emb_dim=c["station_emb_dim"],dropout=c["dropout"],residual_from_b0=c["residual_from_b0"]);m.load_state_dict(c["state_dict"]);m.eval()
        s=pickle.load(open(f.parent/"scaler_mixed_six_seq24.pkl","rb"))["scaler"];assert np.allclose(s.mean_,p.scaler.mean_) and np.allclose(s.scale_,p.scaler.scale_)
        v=_predict(m,_make_loader(p.valid,512,shuffle=False),torch.device("cpu"));t=_predict(m,_make_loader(p.test,512,shuffle=False),torch.device("cpu"))
        assert abs(mae(v[vq],p.valid.y[vq])-c["best_valid_mae"])<2e-3,(k,tag)
        e=t[sh]-T.y[sh];b=mae(T.b0[sh],T.y[sh]);T[f"{k}__{tag}"]=t
        rows.append(dict(cfg=k,run=tag,ep=c["best_epoch"],valid=c["best_valid_mae"],valid_rmse=float(((v[vq]-p.valid.y[vq])**2).mean()**.5),t3880=mae(t[oq],T.y[oq]),t3430=float(e.abs().mean()),rmse3430=float((e**2).mean()**.5),skill=100*(1-float(e.abs().mean())/b)))
D=pd.DataFrame(rows);print("B0 3430",round(b,4));print(D.round(4).to_string(index=False))
D.to_csv("reports/models/retrain_7_3_1/comparison.csv",index=False);T=T[sh];T.drop(columns="th").to_parquet("reports/models/retrain_7_3_1/test_predictions_3430.parquet",index=False)
n=D[D.run=="new"].set_index("cfg")
for g in("lstm","gru"):
    z=n[n.index.str.startswith(g)];x=z.valid.idxmin();print("best valid",x);print("  by station",T.groupby("station_name")[[x+"__new","b0"]].apply(lambda q:pd.Series({"model":mae(q[x+"__new"],T.y[q.index]),"b0":mae(q.b0,T.y[q.index])})).round(3).to_dict("index"))
bl=n[n.index.str.startswith("lstm")].valid.idxmin();bg=n[n.index.str.startswith("gru")].valid.idxmin()
E=pd.DataFrame({c:(T[c]-T.y).abs() for c in[bl+"__new",bg+"__new",bg+"__old"] if c in T});S=E.groupby(T.th.dt.tz_convert("Asia/Ho_Chi_Minh").dt.date);s=S.sum();N=S.size().to_numpy();I=np.random.default_rng(0).integers(0,len(s),(5000,len(s)))
z=(s[bg+"__new"]-s[bl+"__new"]).to_numpy();print("GRU-LSTM best new",(E[bg+"__new"]-E[bl+"__new"]).mean().round(4),np.percentile(z[I].sum(1)/N[I].sum(1),[2.5,97.5]).round(3))
