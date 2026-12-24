"""Strictly local TabPFN-v2 inference and content-addressed query caches."""
import hashlib
import os
from importlib.metadata import version

import numpy as np
import torch
from tqdm import tqdm

from .data import sha, write

WEIGHT = 'tabpfn-v2-classifier-v2_default.ckpt'
SHA256 = 'cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49'


def check(x, n):
    if x.ndim != 2 or x.shape[0] != n or not np.isfinite(x).all() or (np.linalg.norm(x,axis=1)==0).any():
        raise ValueError(f'Invalid embedding matrix {x.shape}, expected {n} nonzero finite rows')
    return x


class FrozenTabPFN:
    def __init__(self, path, seed, device, encoder, ctx, cache):
        os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
        os.environ['TABPFN_STATE_DIR'] = str((cache/'state').resolve())
        os.environ['DO_NOT_TRACK'] = '1'
        os.environ['HF_HUB_OFFLINE'] = '1'
        from tabpfn import TabPFNClassifier
        if version('tabpfn') != '2.2.1' or sha(path) != SHA256:
            raise ValueError('Expected pinned tabpfn==2.2.1 and the specified v2 classifier checkpoint')
        x = encoder.table(ctx)
        y = ctx.y.to_numpy(dtype=np.int64)
        self.clf = TabPFNClassifier(model_path=str(path), device=device, n_estimators=1,
                                    categorical_features_indices=encoder.cat, random_state=seed,
                                    ignore_pretraining_limits=True, fit_mode='fit_with_cache', n_jobs=1)
        self.clf.fit(x, y)
        self.clf.model_.eval().requires_grad_(False)
        key = hashlib.sha256(repr((SHA256,version('tabpfn'),torch.__version__,device,seed,
                                  encoder.cols,encoder.cat,ctx.fp.tolist(),ctx.id.tolist(),
                                  y.tolist(),self.clf.fit_mode)).encode())
        key.update(x.tobytes())
        self.cache = cache / key.hexdigest()[:24]
        self.cache.mkdir(exist_ok=True, parents=True)
        self.width = None

    @torch.no_grad()
    def query(self, x):
        # TabPFN 2.2.1 squeezes single-row queries, so pad just that case.
        data = x if len(x)>1 else np.repeat(x, 2, axis=0)
        h = np.asarray(self.clf.get_embeddings(data, data_source='test'),dtype=np.float32)
        if h.ndim==3 and h.shape[0]==1:
            h = h[0]
        return check(h,len(data))[:len(x)]

    def verify(self, x, out):
        probe = x[:16]
        a = self.query(probe)
        b = np.concatenate([self.query(t) for t in np.array_split(probe,2)])
        c = self.query(probe[::-1].copy())[::-1]
        self.width = a.shape[1]
        stats = {'d':self.width, 'rows':len(a)}
        for name,matrix in [('chunk',b),('reorder',c)]:
            stats[name+'_max_abs'] = float(abs(a-matrix).max())
            stats[name+'_max_relative_l2'] = float((np.linalg.norm(a-matrix,axis=1)/np.linalg.norm(a,axis=1)).max())
        write(out/'embedding_check.json', stats)
        print('TabPFN invariance',stats,flush=True)
        if max(stats['chunk_max_relative_l2'],stats['reorder_max_relative_l2'])>1e-4:
            raise ValueError('TabPFN output changed across batches or permutation')

    def extract(self, name, x, frame, batch=256):
        ids = frame.id.to_numpy()
        if len(ids)!=len(x) or len(set(ids))!=len(ids):
            raise ValueError('Query row mismatch')
        digest = hashlib.sha256(x.tobytes()+ids.tobytes()+str(batch).encode()).hexdigest()[:24]
        blocks = []
        for i in tqdm(range(0,len(x),batch),desc=name):
            path = self.cache / f'{name}-{digest}-{i}.npz'
            part = ids[i:i+batch]
            if path.exists():
                with np.load(path,allow_pickle=False) as stored:
                    if not np.array_equal(stored['id'],part):
                        raise ValueError('Invalid cached row order')
                    h = stored['h']
            else:
                h = self.query(x[i:i+batch])
                tmp = path.with_suffix('.partial.npz')
                np.savez(tmp,id=part,h=h)
                tmp.replace(path)
            if h.shape!=(len(part),self.width):
                raise ValueError('Embedding dimension mismatch')
            blocks.append(check(h,len(part)))
        return np.concatenate(blocks)
