"""Builds one array per network of the evaluation from the public files: the period with the best coverage, sensors with at least 97 % of the reports
(95 % in the snow basin), and linear interpolation of the remaining gaps.  python prepare.py heat museum ..."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os, io, re, sys, zipfile, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import data
RAW, OUT = os.environ['FC_RAW'], os.environ['FC_CACHE']


def window(d, T, P, step, cover=.97, first=None):
    """Window of T slots with the best coverage (search in weekly steps)."""
    ok = d.notna().values; c = np.vstack([np.zeros((1, d.shape[1])), np.cumsum(ok, 0)]); best = None
    for a in range(0, len(d) - T + 1, step):
        n = ((c[a + T] - c[a]) >= cover * T).sum()
        if best is None or n > best[0]: best = (n, a)
    n, a = best; w = d.iloc[a:a + T]; w = w.loc[:, w.notna().mean() >= cover]
    w = w.loc[:, w.std() > 0]
    return w.interpolate(limit_direction='both')


def save(name, d, P, q, T0, Tt, extra=None):
    c = np.corrcoef(d.values.T); dup = [j for j in range(d.shape[1]) if (c[j, :j] > .99999).any()]; d = d.drop(columns=d.columns[dup])   # the same signal listed twice
    A = d.values[..., None] if extra is None else np.stack([d.values] + [e[d.columns].reindex(d.index).interpolate(limit_direction='both').values for e in extra], 2)
    q = np.atleast_1d(np.asarray(q, float)); A = np.round(A / q) * q
    np.savez_compressed(f'{OUT}/series_{name}.npz', X=A, P=P, q=q, wk=np.array(d.index.weekday), T0=T0, Tt=Tt, start=str(d.index[0]), end=str(d.index[-1]))
    print(name, A.shape, d.index[0], d.index[-1], 'missing repeated rows', int((np.abs(np.diff(A[..., 0], axis=0)).sum(1) == 0).sum()), 'dropped duplicates', len(dup), flush=True)


def snow():
    z = zipfile.ZipFile(f'{RAW}/4965459/ar.zip'); T, H = {}, {}
    for n in z.namelist():
        if 'Level_1/2016/' in n and n.endswith('.csv'):
            d = pd.read_csv(io.BytesIO(z.read(n)), low_memory=False); tc = d.columns[0]
            x = [c for c in d.columns if c.lower().startswith('temp')]; r = [c for c in d.columns if c.lower().startswith('rh')]
            t = pd.to_datetime(d[tc], errors='coerce'); mm = re.search(r'node_(\d+)', n); k = n.split('/')[-2].replace(' ', '') + '_' + (mm.group(1) if mm else n.split('/')[-1][:-4])
            for S, c in ((T, x), (H, r)):
                if not c: continue
                s = pd.Series(pd.to_numeric(d[c[0]], errors='coerce').values, index=t); s = s[s.index.notna()]; s = s[~s.index.duplicated()].sort_index().resample('15min').first(); s[(s < -40) | (s > 110)] = np.nan; S[k] = s
    return pd.DataFrame(T), pd.DataFrame(H)


def heat():
    z = zipfile.ZipFile(f'{RAW}/6563114/heat.zip'); E, V = {}, {}
    ix = pd.date_range('2019-10-01', periods=2160, freq='h', tz='UTC')
    for k, n in enumerate(x for x in z.namelist() if '02_processed_final_data/' in x and x.endswith('.csv')):
        d = pd.read_csv(io.BytesIO(z.read(n)), usecols=['time_rounded', 'energy_heat_kwh', 'volume_flow_m3'])
        d.index = pd.to_datetime(d.time_rounded, utc=True); d = d[~d.index.duplicated()].reindex(ix); m = n.split('/')[-1][:-4]
        if d.energy_heat_kwh.notna().mean() > .97: E[m] = d.energy_heat_kwh; V[m] = d.volume_flow_m3
    return pd.DataFrame(E), pd.DataFrame(V)


def homes(n=3000):
    z = zipfile.ZipFile(f'{RAW}/4656091/london_smart_meters_dataset_without_missing_values.zip'); f = z.open(z.namelist()[0]); out = {}; hdr = True; lo = pd.Timestamp('2013-01-07'); L = 48 * 54
    for ln in f:
        s = ln.decode('latin1').strip()
        if hdr:
            if s.lower() == '@data': hdr = False
            continue
        k, t0, v = s.split(':', 2) if s.count(':') < 4 else (s.split(':')[0], s.split(':')[1], s.split(':')[-1])
        t = pd.to_datetime(t0, format='%Y-%m-%d %H-%M-%S'); a = int((lo - t) / pd.Timedelta('30min'))
        if a < 0: continue
        x = v.split(',')
        if len(x) < a + L: continue
        out[k] = np.array(x[a:a + L], float)
        if len(out) >= n: break
    return pd.DataFrame(out, index=pd.date_range(lo, periods=L, freq='30min'))


if __name__ == '__main__':
    todo = sys.argv[1:]
    if 'work' in todo:
        d, P, q = data.workplaces(); save('work', window(d, 2160, 24, 168), 24, q, 1440, 720)
    if 'school' in todo:
        c, _, _ = data.school('CO2'); t, _, _ = data.school('temp')
        c, t = [x.apply(pd.to_numeric, errors='coerce').sort_index().resample('15min').first() for x in (c, t)]
        c = c.loc['2020-09-07':'2020-12-18']; w = window(c, 35 * 96, 96, 7 * 96); save('school', w, 96, [1.], 2688, 672); w2 = w[[k for k in w.columns if k in t.columns and t[k].reindex(w.index).notna().mean() > .9]]; save('school2', w2, 96, [1., .1], 2688, 672, [t])
    if 'museum' in todo:
        T, H = data.museum(0), data.museum(1); f = lambda D: pd.DataFrame({k: v[~v.index.duplicated()].resample('1h').first() for k, v in D.items()}); T, H = f(T), f(H); T[(T < -30) | (T > 60)] = np.nan; H[(H < 0) | (H > 100)] = np.nan
        w = window(T, 2160, 24, 168); save('museum', w, 24, [.1], 1440, 720); save('museum2', w[[k for k in w.columns if H[k].reindex(w.index).notna().mean() > .9]], 24, [.1, 1.], 1440, 720, [H])
    if 'valley' in todo:
        T, H = data.innsbruck('ta'), data.innsbruck('rh'); T1, H1 = [x.resample('15min').first() for x in (T, H)]
        w = window(T1, 35 * 96, 96, 7 * 96); save('valley', w, 96, [.1], 2688, 672); save('valley2', w, 96, [.1, 1.], 2688, 672, [H1])
        T[w.columns].loc[str(w.index[0]):str(w.index[-1])].to_pickle(f'{OUT}/valley_1min.pkl')
    if 'snow' in todo:
        T, H = snow(); w = window(T, 35 * 96, 96, 7 * 96, .95); save('snow', w, 96, [.1], 2688, 672); save('snow2', w[[k for k in w.columns if k in H and H[k].reindex(w.index).notna().mean() > .9]], 96, [.1, 1.], 2688, 672, [H])
    if 'traffic' in todo:
        d = pd.read_csv(f'{RAW}/5724362/PEMS-BAY.csv', index_col=0, parse_dates=True); d = d.resample('15min').first(); d[d == 0] = np.nan; w = window(d, 35 * 96, 96, 7 * 96); save('traffic', w, 96, [.1], 2688, 672)
    if 'heat' in todo:
        E, V = heat(); E = np.floor(E.interpolate(limit_direction='both')); c = np.random.default_rng(0).permutation(E.shape[1]); E.to_pickle(f'{OUT}/heat_all.pkl'); V.to_pickle(f'{OUT}/heat_vol.pkl'); E.index = E.index.tz_localize(None); w = E.iloc[:, c[:256]]; w = w.loc[:, w.std() > 0]; save('heat', w, 24, [1.], 1440, 720)
    if 'homes' in todo:
        d = homes(); d.to_pickle(f'{OUT}/homes_all.pkl'); x = np.log10(np.maximum(d, 0) + .02); c = np.random.default_rng(0).permutation(x.shape[1]); w = x.iloc[:, c[:300]]; w = w.loc[:, (w.std() > .02) & (d[w.columns].max() > .1)].iloc[:, :256]; save('homes', w, 48, [.02], 40 * 48, 14 * 48)
