"""Fixed SYN ablations, matching the DNS development scoring protocol."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from feature_ablation import FEATURES
from epoch_labels import target
from information import mi_matrices, entropy, mi

def analyse(df,out):
    y=target(df)
    pairs=[]
    relevance=[]
    for group,mask in [('benign',y==0),('attack',y==1),('combined',y!=-1)]:
        sub=df.loc[mask,FEATURES]
        folder=out/group
        folder.mkdir(parents=True)
        if len(sub)<2:
            raise ValueError('Insufficient development data')
        z,h,raw,nmi=mi_matrices(sub.to_numpy(float),5)
        p,s=sub.corr(),sub.corr('spearman')
        for name,table in [('pearson',p),('spearman',s),('mi_bits',raw),('nmi',nmi)]:
            pd.DataFrame(table,index=FEATURES,columns=FEATURES).to_csv(folder/(name+'.csv'),na_rep='NA')
        if group=='combined':
            for j,f in enumerate(FEATURES):
                v=mi(z[j],y[mask])
                relevance.append(dict(feature=f,mi_bits=v,fraction_label_entropy=v/entropy(y[mask])))
        for i,j in combinations(range(len(FEATURES)),2):
            a,b,c=p.iat[i,j],s.iat[i,j],nmi[i,j]
            pairs.append(dict(group=group,n=len(sub),first=FEATURES[i],second=FEATURES[j],
                         pearson=a,spearman=b,mi_bits=raw[i,j],nmi=c,
                         candidate=abs(a)>=.9 or abs(b)>=.9 or c>=.8))
    pd.DataFrame(pairs).to_csv(out/'pairs.csv',index=False)
    pd.DataFrame(relevance).to_csv(out/'feature_label_mi.csv',index=False)
