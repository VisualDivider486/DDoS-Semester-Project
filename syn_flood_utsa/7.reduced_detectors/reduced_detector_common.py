"""Reset temporal state at capture boundaries."""
import numpy as np
import baseline_full_v2 as base
from split_tables import sections

def flags(df,keep,stats,detector,m):
    x=df[keep].to_numpy(float)
    fn=getattr(base,detector+'_flags')
    return np.concatenate([fn(x[part],stats,*([m] if detector=='ewma' else []))
                           for part in sections(df)])
