"""Regression checks for discovery, controlled language and semantic replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from traffic.evaluate import discovery_metrics, mapping
from traffic import deepseek
from traffic.microclusters import partition
from traffic.replay import Replay
from traffic.semantic import SemanticMetric, alignment, fit_semantic
from traffic.templates import FIELDS, Templates, describe, select_terms


def context():
    frame = pd.DataFrame({k: np.arange(8) for k in FIELDS})
    return frame.assign(proto='tcp', service='http', state='FIN')


class SemanticChecks(unittest.TestCase):
    @patch('traffic.deepseek.api_key', return_value='test-key')
    @patch('traffic.deepseek.requests.Session.post')
    def test_deepseek_batches_and_cache(self, post, key):
        content = json.dumps({'m0':[0,2,3]})
        post.return_value.json.return_value = dict(choices=[dict(message=dict(content=content))])
        profile = {str(i):dict(fraction=.7,background=.2) for i in range(10)}
        with TemporaryDirectory() as tmp:
            for _ in range(2):
                row = dict(profile=profile)
                deepseek.enrich([row],Path(tmp))
                self.assertEqual(row['terms'],['0','2','3'])
            self.assertEqual(post.call_count,1)
            self.assertEqual(key.call_count,1)
            self.assertEqual(post.call_args.args[0],'https://api.deepseek.com/chat/completions')
            self.assertEqual(post.call_args.kwargs['json']['model'],'deepseek-flash')
            self.assertNotIn('test-key', next(Path(tmp).glob('*.json')).read_text())
        for invalid in ([0,0,1], [1,2,10], [-1,0,1], [True,1,2]):
            with self.assertRaises(ValueError):
                deepseek.decode({'m0':invalid},{'m0':list(profile)})

    def test_template_grounding(self):
        frame = context()
        text = Templates(frame)
        tokens = text.encode(frame)
        changed = frame.assign(id=42, y=1, attack_cat='hidden', label=1)
        np.testing.assert_array_equal(tokens, text.encode(changed))
        self.assertEqual(text.vocab[text.encode(frame.assign(proto='unseen'))[0,0]], 'proto=<other>')
        with TemporaryDirectory() as tmp:
            args = (tokens, np.zeros(len(tokens),dtype=int), text.vocab)
            item = describe(*args, None, Path(tmp))[0]
            offline = {'terms': {item['key']: item['terms'][:3]}}
            self.assertEqual(describe(*args, offline, Path(tmp))[0]['terms'], item['terms'][:3])
            offline['terms'][item['key']][0] = 'hidden'
            with self.assertRaises(ValueError):
                describe(*args, offline, Path(tmp))

    @patch('traffic.templates.requests.post')
    def test_model_response_cache(self, post):
        profile = {'proto=tcp': {}, 'dur=high': {}, 'dpkts=zero': {}}
        content = json.dumps(dict(terms=list(profile)))
        post.return_value.json.return_value = dict(choices=[dict(message=dict(content=content))])
        with TemporaryDirectory() as tmp:
            for _ in range(2):
                self.assertEqual(select_terms(profile,'example',Path(tmp)), list(profile))
            self.assertEqual(post.call_count,1)
            post.return_value.json.return_value = dict(choices=[dict(message=dict(content='{"terms":[]}'))])
            with self.assertRaises(ValueError):
                select_terms(profile,'different',Path(tmp))

    def test_multiple_positives_and_padding(self):
        net = SemanticMetric(3, 6)
        tokens = torch.tensor([[1,2],[1,2],[2,3]])
        torch.testing.assert_close(net.text(tokens),net.text(torch.nn.functional.pad(tokens,(0,3))))
        z = net(torch.cat([torch.randn(3,3), tokens], dim=1))
        alignment(z,tokens).backward()
        self.assertTrue(torch.isfinite(net.words.weight.grad).all())
        self.assertGreater(net.words.weight.grad.abs().sum(),0.)

    def test_groups_and_rejections(self):
        with threadpool_limits(limits=1):
            single,_ = partition(np.ones((1,2)),np.array([50]),42)
            self.assertEqual(single.tolist(),[0])
            x = np.array([[1.,0.],[.99,.01],[.99,-.01],[0.,1.],[.01,.99],[-.01,.99]])
            labels,_ = partition(x,np.full(6,15),42)
            self.assertEqual(len(np.unique(labels)),2)
            self.assertTrue(np.all(labels[:3]==labels[0]))
        truth = np.array([0,4,4,5,5])
        pseudo = np.array([-1,5,-1,4,4])
        stats = discovery_metrics(truth,pseudo,mapping(truth,pseudo))
        self.assertEqual(stats['correct_fraction'],.75)
        self.assertEqual(mapping(truth,np.full(5,-1)),{})

    def test_empty_selection_preserves_teacher(self):
        text = Templates(context())
        x = np.column_stack([np.zeros((8,3)), text.encode(context())])
        features = {k:x for k in ('P','V','D1')}
        with TemporaryDirectory() as tmp, patch('traffic.semantic.warmup',return_value=[]):
            base,after,_,_,_,log = fit_semantic(features,{'P':np.arange(8)%4},
                                                 text,42,'cpu',Path(tmp))
            self.assertIs(base,after)
            self.assertEqual(log['clusters'],0)

    def test_replay_uses_only_old_memory(self):
        features = torch.tensor([[float(i),1.,2.] for i in range(20)])
        bank = Replay(features,torch.arange(20)%4,torch.eye(20),
                      torch.tensor([[99.,2.,3.]]),4,2,capacity=10)
        x,y = bank.sample(torch.eye(20)[:6])
        self.assertEqual(len(bank.x),10)
        self.assertEqual(len(x),4)
        self.assertTrue(torch.isin(x[:,0].long(),bank.indices).all())
        self.assertTrue(torch.equal(x[:,0].long()%4,y))
        self.assertGreater(bank.kl,0.)
