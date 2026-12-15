"""Read calibrated, development and testing tables without altering the split."""
import numpy as np
import pandas as pd
from epoch_labels import target
from feature_ablation import FEATURES

def read_split(root,split,tag):
    df=pd.read_csv(root/{'calibration':'calibration','validation':'development','test':'testing'}[split]/f'features_{tag}.csv',float_precision='round_trip')
    if 'split' in df and not df.split.eq(split).all():
        raise ValueError(f'Unexpected rows in {split}')
    if df.empty or not np.isfinite(df[FEATURES+['epoch_start']].to_numpy(float)).all():
        raise ValueError(f'Invalid measurements in {split}')
    if not df.label.isin([0,1,-1]).all() or df.source.isna().any():
        raise ValueError('Missing labels or source')
    if df.epoch_start.diff().dropna().le(0).any():
        raise ValueError('Epochs must be strictly increasing')
    if split=='calibration':
        if len(df)*float(tag[:-1])!=500 or not df.label.eq(0).all():
            raise ValueError('Expected 500 seconds of benign calibration')
    elif not {0,1}.issubset(set(target(df))):
        raise ValueError(f'Missing scored class in {split}')
    return df

def sections(df):
    src=df.source.to_numpy()
    cuts=np.r_[0,np.flatnonzero(src[1:]!=src[:-1])+1,len(src)]
    return [slice(i,j) for i,j in zip(cuts,cuts[1:])]
