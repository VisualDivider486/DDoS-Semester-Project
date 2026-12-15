"""Two predefined nested paths and the development F1 plot."""
from feature_ablation import FEATURES, GROUPS, SETS as SINGLE
DETECTORS = ('percentile','ewma','cusum')
PATHS = {}
for offset, names in [(0,'ABCDE'),(1,['R1','R2','R3','R4'])]:
    removed = []
    for name, group in zip(names,list(GROUPS.values())[offset:5]):
        removed += group
        PATHS[name] = [f for f in FEATURES if f not in removed]
SETS = {**SINGLE, **PATHS}

def plot(best,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True,layout='constrained')
    for ax,d in zip(axes,DETECTORS):
        rows=best[best.detector==d].set_index('candidate')
        for path,legend in [(['full',*'ABCDE'],'Remove ratios'),(['full','R1','R2','R3','R4'],'Keep ratios')]:
            t=rows.loc[path]
            ax.plot(t.n_features,t.F1,'o-',label=legend)
        ax.set(title=d.upper(),xlabel='Features remaining',ylim=(-.02,1.04),xticks=[16,14,12,10,8,6])
        ax.invert_xaxis()
        ax.grid(alpha=.22)
    axes[0].set_ylabel('Development F1')
    axes[0].legend(loc='lower left')
    fig.suptitle('SYN feature groups   /   '+out.name)
    fig.savefig(out/'ablation.png',dpi=145)
    plt.close(fig)
