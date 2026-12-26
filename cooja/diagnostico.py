import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
F="_fabricados"
MOD=[f"g50_40{F}@{v}" for v in ("con","sin","solo","nada")]+[f"g50_40{F}",f"una_40{F}",f"una_40_sin_mensajes{F}","g50",f"g50_40_sm{F}",f"g50_40_tgcn_nodo{F}",f"g50_40_tgcn_nodo{F}@con",f"g50_40_tgcn_nodo{F}@solo",f"g50_40_tgcn_nodo{F}@sin",f"g50_40_tgcn_nodo{F}@nada","tgcn_nodo","tgcn_nodo_sm"]
def carga(den):
    z=np.load(f"{den}/meta.npz"); G=z["G"].astype(str); S=pd.DataFrame(dict(ata=[g.split(":")[0] for g in G],tipo=[g.split("~")[1] if "~" in g else "" for g in G],ini=z["inicio"],cambio=z["cambio"],g=z["grupo"],red=z["red"],malo=z["malo"]))
    D=pd.DataFrame(dict(fila=np.arange(len(z["t"])),sim=z["sim"],w=z["w"],t=z["t"],hay=z["hay"])).join(S,on="sim"); D["con"]=D.t-10>=D.ini
    E=D[(D.w>=4)&(D.w%2==0)&D.hay&(D.t>=370)&(D.ini.isna()|(D.t+5<D.ini)|D.con)]; c=E.ata.isin(["Blackhole","Rank","Version","DIS","Legitimate"])&(E.tipo=="")
    return S,[E[c&(E.g==k)] for k in range(5)],[E[~c&(E.g==k)] for k in range(5)]
def uno(q):
    den,cor,m=q; S,VE,VU=carga(den); n,_,v=m.partition("@"); R=[]
    for s in (42,43,44):
        for k in range(5):
            Z=[np.load(f"{cor}/{n}/s{s}/p{min(k,o)}{max(k,o)}.npz") for o in range(5) if o!=k]; a,b=VE[k],VU[k]; sa,sb=(1-np.mean([z[f"{x}{v}_{k}"][:,0].astype(float) for z in Z],0) for x in ("P","Pu")); neg=sb[((b.tipo!="")&(b.t-10>=b.cambio)).to_numpy()]
            for V,x in ((a,sa),(b,sb)):
                for i in V.sim.unique():
                    j=((V.sim==i)&V.con).to_numpy()
                    if not j.any(): continue
                    no=sa[((a.ata=="Legitimate")&(a.red==S.red[i])&(a.t-10>=S.ini[i])).to_numpy()]; f=lambda no:roc_auc_score(np.r_[np.ones(j.sum()),np.zeros(len(no))],np.r_[x[j],no]); R.append((m,s,S.ata[i],S.red[i],f(no),f(neg),x[j].mean(),no.mean()))
    return pd.DataFrame(R,columns="modelo semilla ataque red auc cambio punt punt_limpia".split())
if __name__=="__main__":
    den,cor,sal=sys.argv[1:4]
    with ProcessPoolExecutor(8) as ex: T=pd.concat(ex.map(uno,[(den,cor,m) for m in MOD]))
    T.to_csv(sal,index=False); pd.set_option("display.width",250); o=[a for a in "Blackhole Rank Version DIS Sinkhole Selective_Forward Local_Repair Worst_Parent DIO_Flood Random_Rank Data_Flood Gradual_Sinkhole".split() if a in set(T.ataque)]
    for c in ("auc","cambio"): print(c); print(T.pivot_table(index="modelo",columns="ataque",values=c,sort=False)[o].round(2).to_string())
    print("AUC por semilla en Data_Flood"); print(T[T.ataque=="Data_Flood"].pivot_table(index="modelo",columns="semilla",values="auc",sort=False).round(2).to_string())
