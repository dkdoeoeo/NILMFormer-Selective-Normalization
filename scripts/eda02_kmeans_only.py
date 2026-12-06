"""UKDALE EDA 02 (K-means only): low/high ON-power clusters and PMR.
Place in scripts/ and run from the NILMFormer repository root:
    python -m scripts.eda02_kmeans_only
Primary K=2; K=3 is a pre-specified sensitivity check, not chosen by MAE.
Both ON definitions and common-time sensitivity are retained from EDA 02.
No GMM, BIC, or retraining. No data files are edited.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

APPLIANCES = ['Fridge', 'Microwave', 'Kettle', 'WashingMachine', 'Dishwasher']
DEFS = ['builder_status', '1min_power_threshold']
WINDOW = 128
FREQ = '1min'
MINUTE_NS = 60_000_000_000

def load_data(root, house):
    from src.helpers.preprocessing import UKDALE_DataBuilder
    with (root / 'configs/datasets.yaml').open(encoding='utf-8') as f:
        cfg = yaml.safe_load(f)['UKDALE']
    base = root / 'data/UKDALE'
    labels = pd.read_csv(base / f'House{house}' / 'labels.dat', sep=r'\s+',
                         header=None, names=['id', 'name'])
    # Match the alias normalization already used in UKDALE_DataBuilder.
    labels['name'] = labels['name'].str.strip().replace({'dish_washer': 'dishwasher'})
    loaded, inventory = {}, []
    for app in APPLIANCES:
        key = cfg[app]['app']
        channels = labels.loc[labels.name == key, 'id'].tolist()
        row = dict(appliance=app, house=house, local_label=key,
                   matching_channels=';'.join(map(str, channels)), n_matching_channels=len(channels))
        inventory.append(row)
        print(f'{app}: label={key}, channels={channels}', flush=True)
        if not channels:
            row['status'] = 'missing_label'
            continue
        if len(channels) > 1:
            print('  WARNING: multiple channels; builder chooses its usual channel.', flush=True)
        b = UKDALE_DataBuilder(data_path=str(base) + '/', mask_app=key,
                               sampling_rate=FREQ, window_size=WINDOW)
        data, dates = b.get_nilm_dataset(house_indicies=[house])
        if not len(data):
            row['status'] = 'no_valid_windows'
            continue
        if data.ndim != 4 or data.shape[1:] != (2, 2, WINDOW):
            raise ValueError(f'{app}: unexpected shape {data.shape}')
        starts = pd.DatetimeIndex(pd.to_datetime(dates['start_date']))
        if len(starts) != len(data) or starts.hasnans or starts.has_duplicates:
            raise ValueError(f'{app}: invalid window timestamps')
        order = np.argsort(starts.asi8)
        starts = starts[order]
        starts_ns = starts.to_numpy(dtype='datetime64[ns]').astype(np.int64)
        if np.any(np.diff(starts_ns) < WINDOW * MINUTE_NS):
            raise ValueError(f'{app}: overlapping windows')
        times = (starts_ns[:, None] + np.arange(WINDOW) * MINUTE_NS).ravel()
        p = np.asarray(data[order, 1, 0, :], dtype=np.float64).ravel()
        s = np.asarray(data[order, 1, 1, :]).ravel()
        if not np.isfinite(p).all() or not np.isfinite(s).all() or np.any(p < 0):
            raise ValueError(f'{app}: nonfinite or negative power/status; inspect preprocessing')
        threshold = float(b.appliance_param[key]['min_threshold'])
        loaded[app] = dict(t=times, power=p, status=s > 0, threshold=threshold)
        row.update(status='ok', n_valid_windows=len(data), threshold_w=threshold)
        del data, dates
    return loaded, inventory


def mask_for(rec, definition):
    return rec['status'] if definition == DEFS[0] else rec['power'] >= rec['threshold']


def common_records(loaded):
    common = None
    for rec in loaded.values():
        common = rec['t'] if common is None else np.intersect1d(common, rec['t'], assume_unique=True)
    result = {}
    for app, rec in loaded.items():
        idx = np.searchsorted(rec['t'], common)
        if not np.array_equal(rec['t'][idx], common):
            raise ValueError('Timestamp intersection mismatch')
        result[app] = dict(t=common, power=rec['power'][idx], status=rec['status'][idx],
                           threshold=rec['threshold'])
    return result


def fit_and_measure(rec, definition, sample, k, seed):
    """Fit in watts on a fixed random sample, assign ALL ON points in time order."""
    power, t = rec['power'], rec['t']
    active = mask_for(rec, definition)
    on = power[active]
    if len(np.unique(sample)) < k:
        raise ValueError(f'Fewer than {k} distinct fit values')
    model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(sample.reshape(-1, 1))
    if len(np.unique(model.labels_)) != k:
        raise ValueError('Fitted fewer than the requested number of clusters')
    order = np.argsort(model.cluster_centers_.ravel())
    rank = np.empty(k, dtype=int)
    rank[order] = np.arange(k)
    centers = model.cluster_centers_.ravel()[order]
    labels = np.full(len(power), -1, dtype=int)
    labels[active] = rank[model.predict(on.reshape(-1, 1))]
    counts = np.bincount(labels[active], minlength=k)
    shares = counts / len(on)
    # As in the original EDA: only adjacent minutes, never bridge a gap or OFF.
    contiguous = np.diff(t) == MINUTE_NS
    adjacent = contiguous & active[:-1] & active[1:]
    starts = np.flatnonzero(active & ~np.r_[False, adjacent])
    ends = np.flatnonzero(active & ~np.r_[adjacent, False])
    durations, qualifies = [], []
    for lo, hi in zip(starts, ends):
        # Need observed OFF minutes on both sides, otherwise censored.
        if lo == 0 or hi == len(t)-1 or not contiguous[lo-1] or not contiguous[hi]:
            continue
        seq = labels[lo:hi+1]
        persistent = seq[:-1][seq[:-1] == seq[1:]]
        durations.append(len(seq))
        qualifies.append(len(np.unique(persistent)) >= 2)
    durations = np.asarray(durations, dtype=int)
    qualifies = np.asarray(qualifies, dtype=bool)
    long = durations >= 4
    n, nlong = len(durations), int(long.sum())
    p95 = float(np.quantile(on, .95))
    summary = dict(n_valid_minutes=len(t), n_on_minutes=len(on),
                   on_cv=float(on.std()/on.mean()) if on.mean() > 0 else np.nan,
                   n_clusters=k, dominant_state_pct=float(shares.max()*100),
                   min_cluster_share_pct=float(shares.min()*100),
                   min_center_gap_w=float(np.diff(centers).min()),
                   min_center_gap_over_p95=float(np.diff(centers).min()/p95) if p95 > 0 else np.nan,
                   n_complete_on_runs=n, n_persistent_multi_state_runs=int(qualifies.sum()),
                   pmr_pct=float(qualifies.mean()*100) if n else np.nan,
                   n_complete_runs_ge4=nlong, n_persistent_runs_ge4=int(qualifies[long].sum()),
                   pmr_ge4_pct=float(qualifies[long].mean()*100) if nlong else np.nan)
    states = [dict(state=i+1, center_w=float(c), n_on_minutes=int(counts[i]),
                   share_pct=float(shares[i]*100)) for i,c in enumerate(centers)]
    return summary, states, labels


def plot_summary(out, summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    x = np.arange(len(APPLIANCES))
    for ax, col, title in zip(axes, ['pmr_pct','pmr_ge4_pct'],
                              ['All complete ON events','Complete ON events >= 4 min']):
        for j,k in enumerate([2,3]):
            rows = summary[(summary.scope=='all') & (summary.definition==DEFS[0]) & (summary.n_clusters==k)]
            vals = rows.set_index('appliance')[col].reindex(APPLIANCES)
            bars = ax.bar(x + (j-.5)*.36, vals, .36, label=f'K = {k}')
            for b,v in zip(bars,vals):
                if np.isfinite(v):
                    ax.annotate(f'{v:.1f}', (b.get_x()+b.get_width()/2,b.get_height()),
                                xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
        ax.set_title(title); ax.set_xticks(x, labels=APPLIANCES, rotation=25, ha='right')
        ax.set_ylim(0,115); ax.grid(axis='y',alpha=.2); ax.legend()
    axes[0].set_ylabel('Persistent multi-state run ratio (%)')
    fig.suptitle('K-means PMR | Builder ON, all valid observations')
    fig.tight_layout(); fig.savefig(out/'01_pmr_comparison.png',dpi=180); plt.close(fig)


def plot_patterns(out, loaded, primary):
    fig, axes = plt.subplots(len(APPLIANCES), 2, figsize=(12,12), squeeze=False)
    for i,app in enumerate(APPLIANCES):
        hist, ax = axes[i]
        if app not in primary:
            hist.set_title(app+' | no fit'); ax.set_title(app+' | no fit'); continue
        rec = loaded[app]; states, labels = primary[app]
        p = rec['power']; active=rec['status']
        hist.hist(p[active],bins=60,alpha=.65)
        for state in states:
            j = state['state']-1
            hist.axvline(state['center_w'],color=f'C{j+1}',ls='--',label=f"S{j+1}: {state['center_w']:.0f} W")
        hist.set_title(app+' | ON-power distribution'); hist.set_xlabel('Power (W)'); hist.legend(fontsize=8)
        counts=active.reshape(-1,WINDOW).sum(axis=1)
        ids=np.flatnonzero(counts>0)
        w=ids[np.argmin(np.abs(counts[ids]-np.median(counts[ids])))]
        sl=slice(w*WINDOW,(w+1)*WINDOW); xx=np.arange(WINDOW)
        ax.step(xx,p[sl],where='post',color='.55',lw=1)
        for state in states:
            j=state['state']-1; use=labels[sl]==j
            ax.scatter(xx[use],p[sl][use],s=12,color=f'C{j+1}',label=f'S{j+1}')
        ax.set_title(f'{app} | representative window'); ax.set_xlabel('Minute'); ax.set_ylabel('Power (W)'); ax.legend(fontsize=8)
    fig.suptitle('K-means K=2 | Builder ON, all valid observations')
    fig.tight_layout(); fig.savefig(out/'02_power_states.png',dpi=180); plt.close(fig)


def save_csv(out,name,rows):
    pd.DataFrame(rows).to_csv(out/name,index=False,encoding='utf-8-sig')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--house',type=int,default=2,choices=range(1,6))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-fit',type=int,default=1500)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--out',type=Path,default=None)
    args=p.parse_args()
    if args.max_fit<30: p.error('--max-fit must be >= 30')
    root=args.root.resolve(); out=args.out or root/'eda_results'/f'exp02_kmeans_house{args.house}'
    out.mkdir(parents=True,exist_ok=True)
    loaded,inventory=load_data(root,args.house)
    save_csv(out,'label_inventory.csv',inventory)
    if set(loaded)!=set(APPLIANCES):
        raise RuntimeError('Not all five appliances were loaded; inspect label_inventory.csv before comparison')
    common=common_records(loaded)
    save_csv(out,'coverage.csv',[dict(appliance=a,all_valid_minutes=len(r['t']),common_minutes=len(common[a]['t'])) for a,r in loaded.items()])
    summaries, states, skipped, primary = [], [], [], {}
    with threadpool_limits(limits=1):
        for scope, recs in [('all',loaded),('common',common)]:
            for d in DEFS:
                on={a:r['power'][mask_for(r,d)] for a,r in recs.items()}
                eligible={a:v for a,v in on.items() if len(v)>=30 and np.quantile(v,.95)>0}
                nfit=min([args.max_fit]+[len(v) for v in eligible.values()])
                for a,r in recs.items():
                    if a not in eligible:
                        skipped.append(dict(appliance=a,scope=scope,definition=d,reason='insufficient ON data')); continue
                    # Identical sample for K=2 and K=3, same sampling scheme as previous EDA.
                    rng=np.random.default_rng(args.seed)
                    sample=on[a][rng.choice(len(on[a]),nfit,replace=False)]
                    for k in [2,3]:
                        context=dict(appliance=a,house=args.house,scope=scope,definition=d,seed=args.seed,n_fit=nfit)
                        try:
                            result, st, labels=fit_and_measure(r,d,sample,k,args.seed)
                        except ValueError as e:
                            skipped.append(dict(**context,n_clusters=k,reason=str(e))); continue
                        summaries.append(dict(**context,**result))
                        states.extend(dict(**context,n_clusters=k,**v) for v in st)
                        if scope=='all' and d==DEFS[0] and k==2: primary[a]=(st,labels)
    if not summaries: raise RuntimeError('No valid K-means fits')
    save_csv(out,'kmeans_summary.csv',summaries); save_csv(out,'kmeans_states.csv',states)
    if skipped: save_csv(out,'skipped.csv',skipped)
    elif (out/'skipped.csv').exists(): (out/'skipped.csv').unlink()
    df=pd.DataFrame(summaries)
    plot_summary(out,df); plot_patterns(out,loaded,primary)
    print(df[(df.scope=='all') & (df.definition==DEFS[0])][['appliance','n_clusters','on_cv','n_complete_on_runs','pmr_pct','pmr_ge4_pct']].round(3).to_string(index=False))
    print(f'Saved results to {out}')

if __name__=='__main__':
    main()
