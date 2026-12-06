"""NILMFormer EDA 02: exploratory ON-power clustering and state transitions.
Place in scripts/ and run from repository root:
    python -m scripts.eda02_power_states
Uses the same UKDALE_DataBuilder as EDA 01; no model training or data edits.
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
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

APPLIANCES = ['Fridge', 'Microwave', 'Kettle', 'WashingMachine', 'Dishwasher']
DEFS = ['builder_status', '1min_power_threshold']
WINDOW = 128
FREQ = '1min'
MINUTE_NS = 60_000_000_000
REG_SD = .02  # GMM covariance regularization, relative to ON P95
# Exploratory criteria, fixed without using MAE. Not physical state definitions.
RULES = {'relaxed': (.025, .05), 'main': (.05, .10), 'strict': (.10, .15)}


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


def fit_candidates(on, n_fit, seed, max_k):
    scale = max(float(np.quantile(on, .95)), 1e-9)
    rng = np.random.default_rng(seed)
    sample = on[rng.choice(len(on), n_fit, replace=False)].reshape(-1, 1) / scale
    kmax = min(max_k, len(np.unique(sample)), n_fit - 1)
    candidates, models = [], {}
    inertia1 = None
    for k in range(1, kmax + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(sample)
        if k == 1:
            inertia1 = float(km.inertia_)
        sil = np.nan
        if 1 < len(np.unique(km.labels_)) < len(sample):
            sil = float(silhouette_score(sample, km.labels_))
        gm = GaussianMixture(n_components=k, covariance_type='full', n_init=5,
                             max_iter=300, reg_covar=REG_SD**2, random_state=seed).fit(sample)
        lab = gm.predict(sample)
        counts = np.bincount(lab, minlength=k)
        gap = float(np.min(np.diff(np.sort(gm.means_.ravel())))) if k > 1 else np.inf
        share = float(counts.min() / n_fit)
        row = dict(k=k, kmeans_inertia=float(km.inertia_),
                   kmeans_inertia_ratio=float(km.inertia_ / inertia1) if inertia1 > 0 else np.nan,
                   kmeans_silhouette=sil, gmm_bic=float(gm.bic(sample)),
                   gmm_converged=bool(gm.converged_), min_hard_share=share,
                   min_center_gap_over_p95=gap if np.isfinite(gap) else np.nan,
                   center_w=';'.join(f'{x * scale:.6g}' for x in np.sort(gm.means_.ravel())))
        for name, (min_share, min_gap) in RULES.items():
            row['eligible_' + name] = bool(gm.converged_ and (k == 1 or
                (share >= min_share and gap >= min_gap)))
        candidates.append(row)
        models[k] = gm
    if not candidates or not candidates[0]['gmm_converged']:
        raise RuntimeError('GMM k=1 could not converge')
    chosen = {name: min((r for r in candidates if r['eligible_' + name]),
                         key=lambda r: r['gmm_bic'])['k'] for name in RULES}
    chosen['unfiltered'] = min((r for r in candidates if r['gmm_converged']),
                               key=lambda r: r['gmm_bic'])['k']
    for r in candidates:
        r['selected_main'] = r['k'] == chosen['main']
    return scale, candidates, models[chosen['main']], chosen


def summarize(rec, definition, model, scale):
    power, t = rec['power'], rec['t']
    active = mask_for(rec, definition)
    on = power[active]
    k = model.n_components
    order = np.argsort(model.means_.ravel())
    rank = np.empty(k, dtype=int)
    rank[order] = np.arange(k)
    label = np.full(len(power), -1, dtype=int)
    label[active] = rank[model.predict(on.reshape(-1, 1) / scale)]
    counts = np.bincount(label[active], minlength=k)
    shares = counts / counts.sum()
    h = float(-np.sum(shares[shares > 0] * np.log2(shares[shares > 0])))
    # Adjacent ON minutes only; never connect gaps or OFF intervals.
    contiguous = np.diff(t) == MINUTE_NS
    valid_pairs = contiguous & active[:-1] & active[1:]
    left, right = label[:-1][valid_pairs], label[1:][valid_pairs]
    matrix = np.zeros((k, k), dtype=np.int64)
    np.add.at(matrix, (left, right), 1)
    pairs = int(matrix.sum())
    changes = int(pairs - np.trace(matrix))
    # Complete ON runs only (same censoring logic as Exp 1). Count distinct
    # assigned clusters, and a stricter version requiring two consecutive
    # minutes in each of at least two clusters within the event.
    run_starts = np.flatnonzero(active & ~np.r_[False, valid_pairs])
    run_ends = np.flatnonzero(active & ~np.r_[valid_pairs, False])
    run_nstates, persistent_multi = [], []
    for lo, hi in zip(run_starts, run_ends):
        if lo == 0 or hi == len(t)-1 or not contiguous[lo-1] or not contiguous[hi]:
            continue
        seq = label[lo:hi+1]
        run_nstates.append(len(np.unique(seq)))
        persistent = seq[:-1][seq[:-1] == seq[1:]]
        persistent_multi.append(len(np.unique(persistent)) >= 2)
    run_nstates = np.asarray(run_nstates, dtype=int)
    states, transitions = [], []
    for i, g in enumerate(order):
        values = on[label[active] == i]
        states.append(dict(state=i + 1, center_w=float(model.means_[g, 0] * scale),
                           component_sd_w=float(np.sqrt(model.covariances_[g, 0, 0]) * scale),
                           mixture_weight=float(model.weights_[g]), n_on_minutes=int(counts[i]),
                           share_pct=float(shares[i] * 100),
                           assigned_mean_w=float(values.mean()) if len(values) else np.nan,
                           assigned_sd_w=float(values.std()) if len(values) else np.nan))
        for j in range(k):
            transitions.append(dict(from_state=i+1, to_state=j+1, count=int(matrix[i,j]),
                                    row_probability=float(matrix[i,j] / matrix[i].sum())
                                    if matrix[i].sum() else np.nan))
    result = dict(n_valid_minutes=len(power), n_on_minutes=len(on),
                  on_duty_pct=100 * active.mean(), on_p95_w=scale,
                  on_cv=float(on.std()/on.mean()) if on.mean() > 0 else np.nan,
                  n_power_clusters=k, dominant_state_pct=float(shares.max()*100),
                  state_entropy_bits=h, effective_states=float(2**h),
                  n_adjacent_on_pairs=pairs, n_state_changes=changes,
                  transition_rate_pct=100*changes/pairs if pairs else np.nan,
                  n_complete_on_runs=len(run_nstates),
                  median_states_per_run=float(np.median(run_nstates)) if len(run_nstates) else np.nan,
                  multi_state_run_pct=100*float(np.mean(run_nstates>=2)) if len(run_nstates) else np.nan,
                  persistent_multi_state_run_pct=100*float(np.mean(persistent_multi)) if len(run_nstates) else np.nan,
                  median_max_posterior=float(np.median(model.predict_proba(on.reshape(-1,1)/scale).max(axis=1))))
    return result, states, transitions, label


def plot_distributions(out, fits):
    fig, axes = plt.subplots(len(APPLIANCES), 2, figsize=(12, 14), squeeze=False)
    for i, app in enumerate(APPLIANCES):
        xmax = max((float(fits[(app, d)]['on'].max()) for d in DEFS if (app, d) in fits), default=1.)
        xmax = max(xmax, 1.)
        for j, d in enumerate(DEFS):
            ax = axes[i, j]
            ax.set_title(f'{app} | {d}', fontsize=10, loc='left')
            ax.set_xlim(0, xmax * 1.03)
            ax.set_xlabel('Power (W)')
            ax.set_ylabel('Density')
            if (app, d) not in fits:
                ax.text(.5,.5,'No data', transform=ax.transAxes, ha='center'); continue
            f = fits[(app,d)]
            ax.hist(f['on'], bins=np.linspace(0, xmax*1.001, 81), density=True, alpha=.45)
            gm, scale = f['model'], f['scale']
            xx = np.linspace(0, xmax*1.03, 800)
            ax.plot(xx, np.exp(gm.score_samples(xx.reshape(-1,1)/scale))/scale,
                    color='black', lw=1, label='GMM density')
            for state in f['states']:
                color = plt.get_cmap('tab10')((state['state']-1)%10)
                ax.axvline(state['center_w'], color=color, linestyle='--', lw=1.3,
                           label=f"S{state['state']}: {state['center_w']:.0f}W ({state['share_pct']:.1f}%)")
            ax.legend(fontsize=7, loc='upper right')
    fig.suptitle('ON-power distributions: all valid minutes', y=.999)
    fig.tight_layout()
    fig.savefig(out/'01_power_distributions.png', dpi=170, bbox_inches='tight'); plt.close(fig)


def plot_selection(out, candidate_df):
    for d, file in [(DEFS[0], '02_model_selection_builder.png'), (DEFS[1], '03_model_selection_threshold.png')]:
        fig, axes = plt.subplots(len(APPLIANCES), 3, figsize=(12, 13), squeeze=False)
        for i, app in enumerate(APPLIANCES):
            c = candidate_df[(candidate_df.scope == 'all') & (candidate_df.definition == d) & (candidate_df.appliance == app)]
            if c.empty:
                for ax in axes[i]: ax.text(.5,.5,'No data', transform=ax.transAxes, ha='center')
                continue
            k = c.k
            axes[i,0].plot(k, c.kmeans_inertia_ratio, 'o-'); axes[i,0].set_title(f'{app}: elbow', fontsize=10)
            axes[i,1].plot(k, c.kmeans_silhouette, 'o-'); axes[i,1].set_title('K-means silhouette (k >= 2)', fontsize=10)
            bic = c.gmm_bic - c.gmm_bic.min()
            ax = axes[i,2]; ax.plot(k, bic, 'o-', alpha=.65)
            ax.scatter(k[c.eligible_main], bic[c.eligible_main], marker='s', label='Eligible')
            ax.scatter(k[c.selected_main], bic[c.selected_main], marker='*', s=125, label='Selected')
            ax.set_title('GMM BIC minus minimum', fontsize=10); ax.legend(fontsize=7)
            for ax in axes[i]: ax.set_xticks(k); ax.set_xlabel('k'); ax.grid(alpha=.15)
        fig.suptitle(f'Cluster diagnostics | {d}', y=.999)
        fig.tight_layout(); fig.savefig(out/file, dpi=160, bbox_inches='tight'); plt.close(fig)


def plot_patterns(out, loaded, fits):
    fig, axes = plt.subplots(len(APPLIANCES), 1, figsize=(11, 12), squeeze=False)
    for i, app in enumerate(APPLIANCES):
        ax = axes[i,0]; ax.set_ylabel('Power (W)'); ax.set_title(app, loc='left')
        if (app, DEFS[0]) not in fits:
            ax.text(.5,.5,'No data', transform=ax.transAxes, ha='center'); continue
        rec = loaded[app]; f = fits[(app,DEFS[0])]
        counts = rec['status'].reshape(-1,WINDOW).sum(axis=1)
        ids = np.flatnonzero(counts > 0)
        w = ids[np.argmin(np.abs(counts[ids] - np.median(counts[ids])))]
        sl = slice(w*WINDOW, (w+1)*WINDOW)
        p, lab = rec['power'][sl], f['label'][sl]
        x = np.arange(WINDOW)
        ax.step(x, p, where='post', lw=1, color='.55')
        for state in f['states']:
            n = state['state']
            ax.scatter(x[lab==n-1], p[lab==n-1], s=13, color=plt.get_cmap('tab10')((n-1)%10), label=f'S{n}')
        ax.set_xlim(0, WINDOW-1); ax.set_ylim(bottom=0)
        ax.set_title(f'{app} | {pd.Timestamp(rec["t"][sl.start])} | ON {counts[w]}/{WINDOW}', loc='left', fontsize=10)
        ax.legend(fontsize=8, loc='upper right')
    axes[-1,0].set_xlabel('Minute in representative model window')
    fig.tight_layout(); fig.savefig(out/'04_state_patterns.png', dpi=170); plt.close(fig)


def plot_complexity(out, summary):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    cols = [('n_power_clusters','Selected power clusters'), ('dominant_state_pct','Dominant cluster (%)'),
            ('effective_states','Effective number of clusters'), ('transition_rate_pct','ON-to-ON cluster changes (%)')]
    data = summary[summary.scope=='all']
    for ax, (col, title) in zip(axes.flat, cols):
        x = np.arange(len(APPLIANCES))
        for j,d in enumerate(DEFS):
            vals = data[data.definition==d].set_index('appliance')[col].reindex(APPLIANCES)
            ax.bar(x + (j-.5)*.36, vals, width=.36, label=d)
        ax.set_xticks(x, labels=APPLIANCES, rotation=20, ha='right'); ax.set_title(title, fontsize=11)
        ax.grid(axis='y', alpha=.15)
    axes[0,0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/'05_complexity_comparison.png', dpi=170); plt.close(fig)


def save_csv(out, name, rows):
    pd.DataFrame(rows).to_csv(out/name, index=False, encoding='utf-8-sig')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--house', type=int, default=2, choices=range(1,6))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-fit', type=int, default=1500, help='maximum equal-size fit sample per scope and ON definition')
    p.add_argument('--max-k', type=int, default=5, choices=range(2,9))
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()
    if args.max_fit < 30: p.error('--max-fit must be >= 30')
    root = args.root.resolve()
    out = args.out or root/'eda_results'/f'exp02_house{args.house}'
    out.mkdir(parents=True, exist_ok=True)
    loaded, inventory = load_data(root, args.house)
    save_csv(out, 'label_inventory.csv', inventory)
    if not loaded: raise RuntimeError('No usable appliance data')
    common = common_records(loaded)
    coverage = [dict(appliance=a, house=args.house, all_valid_minutes=len(r['t']),
                     common_minutes=len(common[a]['t']), common_pct=100*len(common[a]['t'])/len(r['t']),
                     common_n_appliances=len(loaded)) for a,r in loaded.items()]
    save_csv(out,'coverage.csv',coverage)
    summary, candidates, all_states, transitions, fits, skipped = [], [], [], [], {}, []
    print(f'Common valid minutes across {len(loaded)} appliances: {len(next(iter(common.values()))["t"])}', flush=True)
    with threadpool_limits(limits=1):
        for scope, recs in [('all',loaded),('common',common)]:
            for d in DEFS:
                active = {a:r['power'][mask_for(r,d)] for a,r in recs.items()}
                eligible = {a:v for a,v in active.items() if len(v)>=30 and np.quantile(v,.95)>0}
                nfit = min([args.max_fit]+[len(v) for v in eligible.values()])
                for a,r in recs.items():
                    context = dict(appliance=a, house=args.house, scope=scope, definition=d,
                                   seed=args.seed, n_fit=nfit, max_k=args.max_k)
                    if a not in eligible:
                        skipped.append(dict(**context, n_on_minutes=len(active[a]), reason='fewer than 30 ON minutes or nonpositive P95'))
                        continue
                    print(f'{scope} | {d} | {a} | ON={len(active[a])} | fit={nfit}', flush=True)
                    scale, cs, gm, chosen = fit_candidates(active[a],nfit,args.seed,args.max_k)
                    res, states, trans, label = summarize(r,d,gm,scale)
                    summary.append(dict(**context, **res, k_relaxed=chosen['relaxed'],
                                        k_strict=chosen['strict'], k_unfiltered_bic=chosen['unfiltered']))
                    candidates.extend(dict(**context,**v) for v in cs)
                    all_states.extend(dict(**context,**v) for v in states)
                    transitions.extend(dict(**context,**v) for v in trans)
                    if scope=='all': fits[(a,d)] = dict(on=active[a],model=gm,scale=scale,states=states,label=label)
    if not summary: raise RuntimeError('No appliance has enough ON samples')
    save_csv(out,'state_complexity_summary.csv',summary)
    save_csv(out,'cluster_candidates.csv',candidates)
    save_csv(out,'power_states.csv',all_states)
    save_csv(out,'state_transitions.csv',transitions)
    if skipped: save_csv(out,'skipped.csv',skipped)
    elif (out/'skipped.csv').exists(): (out/'skipped.csv').unlink()
    sdf = pd.DataFrame(summary); cdf = pd.DataFrame(candidates)
    plot_distributions(out,fits); plot_selection(out,cdf); plot_patterns(out,loaded,fits); plot_complexity(out,sdf)
    print(sdf[['appliance','scope','definition','n_fit','n_power_clusters','dominant_state_pct','effective_states','transition_rate_pct','k_relaxed','k_strict']].round(3).to_string(index=False))
    print(f'\nSaved results to: {out}')

if __name__ == '__main__':
    main()
