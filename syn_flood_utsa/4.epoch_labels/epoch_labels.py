"""Read supplied labels or compute the DNS packet-proportion thresholds."""
import numpy as np
import pandas as pd

def labels(df):
    # Use aligned packet counts only where available. Never invent packet labels.
    if {'packet_count','attack_packets'} <= set(df):
        n=df.packet_count.to_numpy(float)
        a=df.attack_packets.to_numpy(float)
        u=df.get('unknown_packets',pd.Series(np.zeros(len(df)))).to_numpy(float)
        counts=np.stack([a,u,n])
        if not (np.isfinite(counts).all() and (counts>=0).all() and
                (counts==np.floor(counts)).all() and (a+u<=n).all()):
            raise ValueError('Invalid packet counts')
        return {f'label_{t}':np.where(n==0,-1,np.where(100*a>=t*n,1,
                np.where(100*(a+u)<t*n,0,-1))) for t in (10,25,50)}
    if 'label_10' in df:
        ys={k:df[k].to_numpy() for k in ('label_10','label_25','label_50')}
        if not all(np.isin(y,[-1,0,1]).all() for y in ys.values()):
            raise ValueError('Invalid sensitivity label')
        return ys
    return {'as_supplied':df.label.to_numpy(int)}

def target(df):
    return next(iter(labels(df).values()))
