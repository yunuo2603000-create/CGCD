"""Local regression checks. No external data downloads or test labels required."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from traffic.data import Encoding, OLD, split, prepare
from traffic.evaluate import mapping, test_metrics, report
from traffic.discovery import cluster, refine
from traffic.learn import Metric


class TrafficChecks(unittest.TestCase):
    def test_metric_and_backward(self):
        m = Metric(42)
        z = m(torch.randn(10,42))
        torch.testing.assert_close(z.norm(dim=1),torch.ones(10))
        m.anchor(z,torch.arange(10)%4).backward()
        for param in m.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_fallback(self):
        s = np.zeros(20)
        mask,history = refine(torch.zeros(20,64),s,.1,42)
        self.assertFalse(mask.any())
        self.assertIn('fallback',history[0])
        self.assertIsNotNone(cluster(np.zeros((1,64)),42)[2])

    def test_fixed_matching(self):
        y = np.array([0,1,4,4,5,5,5])
        p = np.array([5,4,6,6,4,4,7])
        lookup = mapping(y,p)
        self.assertEqual(lookup,{6:4,4:5})
        stats = test_metrics(y,y,np.array([0,1,6,6,4,4,7]),lookup)
        self.assertAlmostEqual(stats['novel_accuracy'],.8)
        self.assertEqual(stats['unmatched'],1)
        self.assertEqual(mapping(y,np.zeros_like(y)),{})

    def test_real_data_isolation(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            a,b,cols,_ = prepare(Path(__file__).resolve().parent/'UNSW-NB15',out)
            parts,spec = split(a,b,42,out/'42')
            self.assertEqual(spec['actual'],1174)
            self.assertTrue(all(parts[k].y.max()<OLD for k in ('C','P','V')))
            self.assertEqual(parts['D1'].y.value_counts().sort_index().tolist(),[235]*4+[1174]*2)
            enc = Encoding(parts['C'],cols)
            unseen = parts['P'].iloc[:1].copy()
            unseen['proto'] = 'unseen-protocol'
            self.assertEqual(enc.table(unseen)[0,cols.index('proto')],0)

    def test_synthetic_scoring(self):
        # Small simulated scores exercise both decision outcomes.
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            def record(n):
                return {'test':dict(macro_f1=.5,novel_accuracy=n,old_drop_pp=1.)}
            for n,choice in ((.55,'D'),(.35,'B')):
                report(out,{s:{'B':record(.4),'D':record(n)} for s in (42,43,44)})
                self.assertEqual(json.loads((out/'decision.json').read_text())['decision'],choice)


if __name__=='__main__':
    unittest.main()
