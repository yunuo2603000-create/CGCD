"""Prepare immutable row lists. Only the evaluator reads D1 and test truth."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CLASSES = ['Normal', 'Generic', 'Exploits', 'Fuzzers', 'DoS', 'Reconnaissance']
OLD = 4
CAT = ['proto', 'service', 'state']


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def counts(frame):
    return {str(k): int(v) for k, v in frame.attack_cat.value_counts().items()}


def prepare(root, out):
    paths = [root / f'UNSW_NB15_{s}-set.csv' for s in ('training', 'testing')]
    frames = [pd.read_csv(p, encoding='utf-8-sig', low_memory=False,
                          keep_default_na=False, na_values=['', 'NaN', 'NULL']) for p in paths]
    train, test = frames
    cols = [c for c in train if c not in ('id', 'label', 'attack_cat')]
    if len(cols) != 42 or list(train) != list(test) or not set(CAT) <= set(cols):
        raise ValueError('Expected two aligned UNSW-NB15 files with 42 input fields')
    for frame in frames:
        if not frame.id.is_unique or frame.id.isna().any():
            raise ValueError('Invalid source id')
        frame['attack_cat'] = frame.attack_cat.str.strip()
        for col in cols:
            if col in CAT:
                frame[col] = frame[col].astype('string').str.strip().fillna('<NA>')
            else:
                x = pd.to_numeric(frame[col], errors='raise').astype('float64')
                frame[col] = x.replace([np.inf, -np.inf], np.nan).mask(x == 0, 0.)
        # Canonical numeric types across files, no label or row number in the digest.
        frame['fp'] = [hashlib.sha256(repr(row).encode()).hexdigest()
                       for row in frame[cols].itertuples(index=False, name=None)]
    bad = train.groupby('fp').attack_cat.transform('nunique') > 1
    clean = train.loc[~bad].drop_duplicates('fp', keep='first')
    pool = clean[clean.attack_cat.isin(CLASSES)].copy()
    six = test[test.attack_cat.isin(CLASSES)]
    # Exclude even the fingerprints rejected from training. Preserve natural test frequency.
    kept = six[~six.fp.isin(train.fp)].copy()
    report = dict(files={p.name: sha(p) for p in paths}, columns=cols,
                  train_raw=counts(train), conflict_groups=int(train.loc[bad, 'fp'].nunique()),
                  conflict_rows=int(bad.sum()), duplicate_rows=len(train)-bad.sum().item()-len(clean),
                  train_clean=counts(clean), train_six=counts(pool), test_raw=counts(test),
                  test_six_before=counts(six), test_overlap_removed=len(six)-len(kept),
                  test_six_after=counts(kept))
    if set(kept.attack_cat) != set(CLASSES):
        raise ValueError('A class is missing after test overlap removal')
    for frame in (pool, kept):
        frame['y'] = frame.attack_cat.map(CLASSES.index)
    write(out / 'audit.json', report)
    print('Clean train', counts(pool), 'test', len(kept), flush=True)
    return pool, kept, cols, report


def split(pool, test, seed, out):
    rng = np.random.default_rng(seed)
    n = min(1500, int(pool.y.value_counts().reindex(range(6), fill_value=0).min()))
    c, v, old_d = 256, 120, round(n * 0.2)
    p = n-c-v-old_d
    if p <= 0:
        raise ValueError('Insufficient samples for context + calibration')
    lists = {k: [] for k in ['C','P','V','D1']}
    for i in range(6):
        ids = rng.choice(pool.index[pool.y == i].to_numpy(), n, replace=False)
        if i < OLD:
            for key, rows in zip(lists, np.split(ids, [c, c+p, c+p+v])):
                lists[key].extend(rows)
        else:
            lists['D1'].extend(ids)
    parts = {k: pool.loc[rng.permutation(ids)].reset_index(drop=True) for k, ids in lists.items()}
    combined = pd.concat(parts.values())
    if not combined.fp.is_unique or combined.fp.isin(test.fp).any():
        raise ValueError('Split leakage')
    parts['test'] = test.reset_index(drop=True)
    (out/'offline').mkdir(parents=True, exist_ok=True)
    for k, frame in parts.items():
        frame[['id','fp']].to_csv(out/f'{k}.csv', index=False)
        if k in ('D1','test'):
            frame[['id','y']].to_csv(out/'offline'/f'{k}_truth.csv', index=False)
    config = dict(seed=seed, order=CLASSES, requested=1500, actual=n, context=c, projection=p,
                  calibration=v, d1_old=old_d, d1_new=n, totals={k:len(f) for k,f in parts.items()})
    write(out/'split.json', config)
    print('Quota', config, flush=True)
    return parts, config


class Encoding:
    def __init__(self, context, cols):
        self.cols = cols
        self.cat = [cols.index(c) for c in CAT]
        self.num = [i for i,c in enumerate(cols) if c not in CAT]
        self.maps = {c: {v:i+1 for i,v in enumerate(sorted(set(context[c])-{'<NA>'}))} for c in CAT}
        self.medians = {cols[i]:float(context[cols[i]].median()) for i in self.num}
        self.medians = {k: v if np.isfinite(v) else 0. for k,v in self.medians.items()}
        x = self.table(context)
        self.onehot = OneHotEncoder(sparse_output=False, handle_unknown='ignore', dtype=np.float32,
                                   categories=[np.arange(len(self.maps[c])+1) for c in CAT])
        self.onehot.fit(x[:,self.cat])
        self.scale = StandardScaler().fit(x[:,self.num])

    def table(self, frame):
        x = frame[self.cols].copy()
        for c,lookup in self.maps.items():
            x[c] = x[c].map(lookup).fillna(0)
        return x.fillna(self.medians).to_numpy(dtype=np.float64)

    def raw(self, x):
        return np.column_stack([self.scale.transform(x[:,self.num]),
                                self.onehot.transform(x[:,self.cat])]).astype(np.float32)
