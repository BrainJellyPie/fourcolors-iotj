"""Readers for the public files.  hospital, freiburg, co2, and load are the design networks."""
import os, io, glob, json, zipfile, numpy as np, pandas as pd
RAW = os.environ.get('FC_RAW', '')


def hospital():
    ti = pd.read_csv(f'{RAW}/15356528/Ti_filled.csv', encoding='latin1', index_col=0)
    ti.index = pd.to_datetime(ti.index)
    return _r(ti.interpolate(limit_direction='both').values[..., None], [.1]), 24, [.1], ti.index


def freiburg():
    d = pd.read_csv(f'{RAW}/12732565/Freiburg_AWS_20220901_20230831_gap_filled_data_ta_rh_Plein_et_al.csv', names=['t', 'station', 'variable', 'value', 'type'], skiprows=1)
    a = d[d.variable == 'Ta_deg_C'].pivot_table(index='t', columns='station', values='value').interpolate(limit_direction='both')
    a.index = pd.to_datetime(a.index)
    return _r(a.values[..., None], [.1]), 24, [.1], a.index


def co2():
    c = pd.read_csv(f'{RAW}/15878605/hourly_icos_cities_removed_outliers.csv').pivot_table(index='date', columns='site', values='value')
    c = c[(c.index >= '2023-01-01 00:00:00') & (c.index <= '2023-05-31 23:00:00')]
    c = c.loc[:, c.notna().mean() >= .9].interpolate(limit_direction='both'); c.index = pd.to_datetime(c.index)
    return _r(c.values[..., None], [1.]), 24, [1.], c.index


def load():
    d = pd.read_csv(io.BytesIO(zipfile.ZipFile(f'{RAW}/uci/eld.zip').read('LD2011_2014.txt')), sep=';', decimal=',', index_col=0, parse_dates=True)
    d = d[d.index >= '2012-01-01']
    e = d.values[96 * 200:96 * 260]; ok = (e > 0).all(0); e = e[:, ok]; m = e.mean(0); e = e[:, np.argsort(m)[30:230]]
    e = e[:, np.random.default_rng(0).permutation(e.shape[1])[:128]]
    return _r(np.log10(e)[..., None], [.005]), 96, [.005], d.index[96 * 200:96 * 260]


# ---------- networks of the evaluation (snow basin, heat meters, home power, and freeways: prepare.py) ----------
def workplaces():
    fs = sorted(glob.glob(f'{RAW}/7615376/Ta_data_workplace_*.csv'))
    d = pd.concat({os.path.basename(f)[18:21]: pd.read_csv(f, index_col=1, encoding='latin1')['MoBiMet data'] for f in fs}, axis=1)
    d.index = pd.to_datetime(d.index)
    return d, 24, [.1]


def school(var='CO2'):
    z = zipfile.ZipFile(f'{RAW}/23317530/school_open_data_EST.zip')
    d = pd.read_csv(io.BytesIO(z.read(f'school_open_data_EST/school_{var}.csv')), index_col=0, encoding='latin1', low_memory=False)
    d.index = pd.to_datetime(d.index)
    return d, None, [1.] if var == 'CO2' else [.1]


def museum(var=0):
    z = zipfile.ZipFile(f'{RAW}/11067676/Klimadata.zip'); out = {}
    for n in sorted(x for x in z.namelist() if '/M' in x):
        for k, v in pd.read_excel(io.BytesIO(z.read(n)), sheet_name=None, header=None).items():
            if v.shape[1] == 1:
                v = v[0].astype(str).str.split(',', expand=True)
            try:
                t = pd.to_datetime(v[0], errors='coerce'); x = pd.to_numeric(v[1 + var], errors='coerce')
            except Exception:
                continue
            s = pd.Series(x.values, index=t); s = s[s.index.notna()]; s = s[~s.index.duplicated()].sort_index()
            if len(s) > 100: out[k] = s
    return out


def innsbruck(var='ta'):
    import netCDF4
    out = []
    for f in sorted(glob.glob(f'{RAW}/4672313/20*_hobo.nc')):
        d = netCDF4.Dataset(f)
        ids = [str(x) for x in np.array(d['hobo_id'][:]).ravel()]
        t = pd.to_datetime(np.asarray(d['time'][:]), unit='s')
        x = np.ma.filled(d[var][:].astype(float), np.nan).T
        x[np.abs(x) > 900] = np.nan
        out.append(pd.DataFrame(x, index=t, columns=ids))
    return pd.concat(out)


def _r(A, q):
    q = np.asarray(q); return np.round(A / q) * q
