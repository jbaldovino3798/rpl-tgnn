import sys; from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd; from sklearn.metrics import roc_auc_score,f1_score
import diagnostico as D
K,V,N=["Blackhole","Rank","Version","DIS"],["Sinkhole","Selective_Forward","Local_Repair","Worst_Parent"],["DIO_Flood","Random_Rank","Data_Flood","Gradual_Sinkhole"]
def uno(q):
    sem,m=q; den,cor,L=m.split(":"); S,VE,VU=D.carga(den); R=[]; mf=[]
    for s in sem:
        for k in range(5):
            r={x:[] for x in ("P","Pu","Q","Qu")}
            for t in L.split("+"):
                c,_,v=t.partition("@"); c,_,otra=c.partition("%"); Z=[np.load(f"{otra or cor}/{c}/s{s}/p{min(k,o)}{max(k,o)}.npz") for o in range(5) if o!=k]
                for x in r: r[x].append(np.mean([z[f"{x}{v}_{k}"].astype(float) for z in Z],0))
            r={x:np.mean(y,0) for x,y in r.items()}; a,b=VE[k],VU[k]; sa,sb=1-r["P"][:,0],1-r["Pu"][:,0]; neg=sb[((b.tipo!="")&(b.t-10>=b.cambio)).to_numpy()]; mf.append(f1_score(np.where(a.con,a.ata.map({n:i+1 for i,n in enumerate(K)}).fillna(0),0).astype(int),r["P"].argmax(1),average="macro",labels=range(5)))
            for W,x,nod in ((a,sa,r["Q"]),(b,sb,r["Qu"])):
                for i in W.sim.unique():
                    ini=S.cambio[i] if S.tipo[i] else S.ini[i]
                    if ini!=ini: continue
                    j=((W.sim==i)&(W.t-10>=ini)).to_numpy(); no=sa[((a.ata=="Legitimate")&(a.red==S.red[i])&(a.t-10>=ini)).to_numpy()]; f=lambda no:roc_auc_score(np.r_[np.ones(j.sum()),np.zeros(len(no))],np.r_[x[j],no]); R.append((S.tipo[i] or S.ata[i],f(no),np.nan if S.tipo[i] else f(neg),np.nan if S.tipo[i] or not nod.shape[1] else np.mean(nod[j,1:].argmax(1)+1==S.malo[i])))
    t=pd.DataFrame(R,columns="caso auc cambio nodo".split()).groupby("caso").mean(); g=lambda c,L:t[c].reindex(L).mean()
    return pd.Series({"conoc":g("auc",K),"viejos":g("auc",V),"nuevos":g("auc",N),"cam_con":g("cambio",K),"cam_vie":g("cambio",V),"cam_nue":g("cambio",N),"macro":np.mean(mf),"nodo":g("nodo",K),"nodo_vie":g("nodo",V),"nodo_nue":g("nodo",N),**{"· "+c:t.auc.get(c,np.nan) for c in K+V+N+["Apagado","Nuevo","Trafico","Radio","Reparacion"]}},name=m.split(":",1)[1])
if __name__=="__main__":
    q=[(sys.argv[1].split(","),m) for m in sys.argv[2:]]
    with ProcessPoolExecutor(min(6,len(q))) as ex: T=pd.concat(ex.map(uno,q),axis=1)
    for i,c in enumerate(T): print(f"[{i}] {c}")
    T.columns=[f"[{i}]" for i in range(T.shape[1])]; print(T.round(3).to_string())
