"""CGCD warm start, proxy expansion, replay and distillation on traffic."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from losses import Proxy_Anchor
from .data import OLD
from .discovery import cluster, refine


class Metric(nn.Module):
    def __init__(self, width, k=OLD):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(width,256),nn.ReLU(),nn.Linear(256,64))
        self.anchor = Proxy_Anchor(k,64,mrg=.1,alpha=32)

    def forward(self, x):
        return F.normalize(self.project(x),dim=1)

    def logits(self, z):
        return F.linear(z,F.normalize(self.anchor.proxies,dim=1))


def train(net,x,y,epochs,teacher=None,sigma=None):
    opt = torch.optim.AdamW([{'params':net.project.parameters(),'lr':.001},
                             {'params':net.anchor.parameters(),'lr':.01}],weight_decay=.0001)
    history = []
    net.train()
    for _ in range(epochs):
        total = 0.
        for idx in torch.randperm(len(y),device=x.device).split(128):
            xb,yb = x[idx],y[idx]
            z = net(xb)
            kd = z.new_zeros(())
            if teacher is not None:
                old = yb<OLD
                if old.any():
                    with torch.no_grad():
                        target = teacher(xb[old])
                    kd = torch.linalg.vector_norm(z[old]-target,dim=1).mean()
                with torch.no_grad():
                    replay_y = torch.randint(OLD,(len(idx),),device=x.device)
                    mu = F.normalize(teacher.anchor.proxies,dim=1)[replay_y]
                    replay = F.normalize(mu+torch.randn_like(mu)*sigma,dim=1)
                z = torch.cat([z,replay])
                yb = torch.cat([yb,replay_y])
            loss = net.anchor(z,yb)+kd
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite CGCD loss')
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        history.append(total/len(y))
    net.eval()
    return history


def fit(features, supervised, seed, device, out, epochs):
    """No V, D1 or test labels are accepted by this function."""
    torch.manual_seed(seed)
    x = {k:torch.as_tensor(v,dtype=torch.float32,device=device) for k,v in features.items()}
    init_x = torch.cat([x[k] for k in supervised])
    init_y = torch.as_tensor(np.concatenate(list(supervised.values())),device=device,dtype=torch.long)
    if init_y.min()<0 or init_y.max()>=OLD:
        raise ValueError('Unexpected novel label in supervised set')
    base = Metric(init_x.shape[1]).to(device)
    log = {'initial_loss':train(base,init_x,init_y,epochs[0])}
    base.requires_grad_(False)
    with torch.no_grad():
        sigma = base(x['P']).std(dim=0)
        z = base(x['D1'])
        val = base.logits(base(x['V'])).amax(1).cpu().numpy()
        threshold = float(np.percentile(val,5))
        cos = base.logits(z).cpu().numpy()
        score = cos.max(1)
    old,history = refine(z,score,threshold,seed)
    log.update(threshold=threshold, refinement=history, candidates=int((~old).sum()))
    z = z.cpu().numpy()
    labels, centers, failure = cluster(z[~old],seed)
    pseudo = cos.argmax(1)
    pseudo[~old] = -1
    updated = None
    if failure:
        log.update(expansion_failure=failure,clusters=0)
    else:
        k = len(centers)
        pseudo[~old] = OLD+labels
        updated = deepcopy(base).requires_grad_(True)
        updated.anchor = Proxy_Anchor(OLD+k,64,mrg=.1,alpha=32).to(device)
        with torch.no_grad():
            updated.anchor.proxies[:OLD].copy_(base.anchor.proxies)
            updated.anchor.proxies[OLD:].copy_(torch.as_tensor(centers,device=device))
        targets = torch.as_tensor(pseudo,dtype=torch.long,device=device)
        losses = train(updated,x['D1'],targets,epochs[1],base,sigma)
        log.update(clusters=k,incremental_loss=losses)
    out.mkdir(exist_ok=True,parents=True)
    torch.save({'initial':base.state_dict(),'updated':updated.state_dict() if updated else None,
                'input_dim':init_x.shape[1], 'threshold':threshold, 'seed':seed},out/'model.pt')
    np.savez(out/'discovery.npz',z=z,score=score,old=old,pseudo=pseudo)
    return base,updated,z,pseudo,{'zero':score<0,'initial':score<threshold,'refined':~old},log


@torch.inference_mode()
def predict(net, x):
    device = next(net.parameters()).device
    return torch.cat([net.logits(net(block.to(device))).argmax(1).cpu()
                      for block in torch.as_tensor(x,dtype=torch.float32).split(2048)]).numpy()
