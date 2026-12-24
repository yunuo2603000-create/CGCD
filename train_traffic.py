"""Traffic entry point for the CGCD project. See README.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from traffic.data import Encoding, prepare, split, write, sha
from traffic.evaluate import diagnostic, detection, discovery_metrics, mapping, test_metrics, report
from traffic.features import FrozenTabPFN, WEIGHT, SHA256
from traffic.learn import fit, predict
from traffic.semantic import fit_semantic
from traffic.templates import Templates

ROOT = Path(__file__).resolve().parent


def run_seed(args, seed, parts, cols, folder):
    ctx = parts['C']
    enc = Encoding(ctx,cols)
    write(folder/'encoding.json',dict(categorical=enc.maps,medians=enc.medians,
          numeric_mean=enc.scale.mean_.tolist(),numeric_scale=enc.scale.scale_.tolist()))
    frames = {k:f[['id',*cols]] for k,f in parts.items()}
    tables = {k:enc.table(frames[k]) for k in ('C','P','V','D1')}
    labels = {k:parts[k].y.to_numpy() for k in ('C','P')}
    experiments = {}
    diagnostic_inputs = {}
    results = {}
    if args.branch in ('mlp','both'):
        raw = {k:enc.raw(v) for k,v in tables.items()}
        diagnostic_inputs['A'] = raw['D1']
        experiments['B'] = (raw,labels)
    if args.branch in ('tabpfn','both','semantic'):
        torch.manual_seed(seed)
        tab = FrozenTabPFN(ROOT/'weights'/WEIGHT,seed,args.device,enc,ctx,args.cache)
        tab.verify(tables['P'],folder)
        h = {k:tab.extract(k,tables[k],frames[k]) for k in ('P','V','D1')}
        if args.branch != 'semantic':
            diagnostic_inputs['C'] = h['D1']
        scaler = StandardScaler().fit(h['P'])
        np.savez(folder/'p_scaler.npz',mean=scaler.mean_,scale=scaler.scale_)
        scaled = {k:scaler.transform(v) for k,v in h.items()}
        if args.branch == 'semantic':
            templates = Templates(frames['C'])
            aligned = {k: np.column_stack([v, templates.encode(frames[k])]).astype(np.float32)
                       for k,v in scaled.items()}
            experiments['S'] = (aligned, {'P':labels['P']})
        else:
            experiments['D'] = (scaled,{'P':labels['P']})

    # Fit all models before opening D1 truth. Do not pass any evaluation arrays to fit.
    models = {}
    for group,(features,train_y) in experiments.items():
        print(seed,group,'start',flush=True)
        if group == 'S':
            model = fit_semantic(features,train_y,templates,seed,args.device,folder/group,
                                 args.descriptors,not args.no_replay,args.cache/'descriptors')
        else:
            model = fit(features,train_y,seed,args.device,folder/group,(20,10))
        models[group] = model
        diagnostic_inputs[group] = model[2]
        print(seed,group,'estimated clusters',model[-1]['clusters'],flush=True)
    d1_y = parts['D1'].y.to_numpy()
    for group in sorted(diagnostic_inputs):
        g = results[group] = {}
        if group != 'S':
            g['diagnostic'] = diagnostic(diagnostic_inputs[group],d1_y,seed)
        if group not in models:
            continue
        before,after,_,pseudo,splits,log = models[group]
        lookup = mapping(d1_y,pseudo)
        g.update(train=log,detection=detection(d1_y,splits),mapping=lookup)
        if group == 'S':
            g['discovery'] = discovery_metrics(d1_y,pseudo,lookup)
        write(folder/group/'mapping.json',lookup)
    write(folder/'development.json',results)
    if args.score_test:
        # The lock is written before any independent test embedding or scoring.
        lock = dict(seed=seed,branch=args.branch,device=args.device,weight=SHA256,
                    files={str(f.relative_to(ROOT)):sha(f) for f in
                           [Path(__file__).resolve(),ROOT/'losses.py',*sorted((ROOT/'traffic').glob('*.py'))]},
                    splits={p.name:sha(p) for p in folder.glob('*.csv')},
                    inputs={p.name:sha(p) for p in (folder/'split.json',folder.parent/'audit.json')},
                    trained={g:{k:sha(folder/g/k) for k in ('model.pt','mapping.json')} for g in models})
        if 'S' in models:
            lock['semantic'] = dict(chat_model=args.chat_model,replay=not args.no_replay,
                                    descriptor_sha=args.descriptor_sha,
                                    templates=sha(folder/'S/templates.json'),
                                    microclusters=sha(folder/'S/microclusters.json'))
        write(folder/'test_lock.json',lock)
        test = enc.table(frames['test'])
        for group,(before,after,*_) in models.items():
            if after is None:
                continue
            if group=='B':
                x = enc.raw(test)
            else:
                x = scaler.transform(tab.extract('test',test,frames['test']))
                if group == 'S':
                    x = np.column_stack([x,templates.encode(frames['test'])]).astype(np.float32)
            pred0,pred1 = predict(before,x),predict(after,x)
            np.savez(folder/group/'test_predictions.npz',id=frames['test'].id.to_numpy(),
                     initial=pred0,incremental=pred1)
            g = results[group]
            g['test'] = test_metrics(parts['test'].y.to_numpy(),pred0,pred1,g['mapping'])
        write(folder/'results.json',results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'UNSW-NB15')
    parser.add_argument('--out',type=Path,default=ROOT/'traffic_runs')
    parser.add_argument('--seeds',type=int,nargs='+',choices=[42,43,44],default=[42,43,44])
    parser.add_argument('--branch',choices=['both','mlp','tabpfn','semantic'],default='both')
    description = parser.add_mutually_exclusive_group()
    description.add_argument('--chat-model',help='Use a chat completions model for microcluster descriptors')
    description.add_argument('--descriptor-file',type=Path,help='Offline terms keyed by microcluster profile digest')
    parser.add_argument('--no-replay',action='store_true',help='Disable semantic replay for ablation')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only',action='store_true')
    mode.add_argument('--score-test',action='store_true',help='Lock configurations and score the independent test set')
    args = parser.parse_args()
    if (args.chat_model or args.descriptor_file or args.no_replay) and args.branch != 'semantic':
        parser.error('Descriptor options and --no-replay require --branch semantic')
    args.descriptors = args.chat_model
    args.descriptor_sha = None
    if args.descriptor_file:
        payload = args.descriptor_file.read_bytes()
        args.descriptors = json.loads(payload)
        args.descriptor_sha = hashlib.sha256(payload).hexdigest()
    args.cache = args.out/'cache'
    if args.score_test:
        args.out = args.out/'locked'
    if args.branch!='both':
        args.out = args.out/args.branch
    if args.chat_model:
        args.out = args.out/('chat_'+hashlib.sha256(args.chat_model.encode()).hexdigest()[:12])
    if args.descriptor_sha:
        args.out = args.out/('offline_'+args.descriptor_sha[:12])
    if args.no_replay:
        args.out = args.out/'no_replay'
    if args.seeds!=[42,43,44]:
        args.out = args.out/('seeds_'+'_'.join(map(str,args.seeds)))
    if args.prepare_only:
        args.out = args.out/'prepared'
    if args.device=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable, use --device cpu')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True,warn_only=True)
    pool,test,cols,audit = prepare(args.data,args.out)
    results = {}
    with threadpool_limits(limits=1,user_api='blas'):
        for seed in args.seeds:
            folder = args.out/str(seed)
            parts,config = split(pool,test,seed,folder)
            if args.prepare_only:
                continue
            results[seed] = run_seed(args,seed,parts,cols,folder)
            report(args.out, results)
    print('Saved to',args.out,flush=True)


if __name__=='__main__':
    main()
