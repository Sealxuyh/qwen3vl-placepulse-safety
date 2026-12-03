"""Mocked orchestration test: validate data boundaries, not model inference."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import run_promptagent as run


class FlowTests(unittest.TestCase):
    def test_search_then_separate_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'config.json').write_text('{}')
            (root / 'train.jsonl').write_text('fixture')
            (root / 'val.jsonl').write_text('fixture')
            train = [dict(pair_id=f'train{i}', label='A') for i in range(200)]
            val = [dict(pair_id=f'val{i}', label='A') for i in range(644)]
            phase = ['search']
            seen_errors, seen_rewards, reads = [], [], []
            scorer = types.ModuleType('fake_scoring')
            scorer.__file__ = run.__file__
            def load_rows(path, **kw):
                name = Path(path).name
                reads.append(name)
                self.assertNotEqual(name, 'test.jsonl')
                if phase[0] == 'search':
                    self.assertEqual(name, 'train.jsonl')
                return train if name == 'train.jsonl' else val
            scorer.load_rows = load_rows
            scorer.metrics = lambda rows, p, ps: (dict(n=len(rows), accuracy=sum(p)/len(p), swap_consistency=1.0, pred_A_rate=.5), rows)
            scorer.write_predictions = lambda rows, path: Path(path).write_text('fixture')
            torch = types.SimpleNamespace(manual_seed=lambda seed: None)
            baseline = 'baseline'
            owner = self
            class Target:
                def __init__(self, *args):
                    self.gpu = 0
                    self.scoring = scorer
                def reward(self, rows, prompt):
                    seen_rewards.extend(r['pair_id'] for r in rows)
                    return .5 if prompt == baseline else .6
                def errors(self, rows, prompt, rng, wanted):
                    seen_errors.extend(r['pair_id'] for r in rows)
                    return [dict(r, pred='B', p_A=.2, prediction_probability=.8) for r in rows[:wanted]]
                def score(self, rows, prompt, category):
                    owner.assertEqual(category, 'validation')
                    owner.assertEqual(len(rows), 644)
                    return [1.0 if prompt != baseline else 0.0]*len(rows), [0.0]*len(rows)
            class Optimizer:
                def __init__(self, *args):
                    self.devices = [1, 2, 3]
                def generate(self, text, *, errors=None, call_type, parent_id, branch):
                    owner.assertEqual(phase[0], 'search')
                    if call_type == 'reflection':
                        owner.assertEqual(len(errors), 5)
                        owner.assertTrue(all(r['pair_id'].startswith('train') for r in errors))
                        return 'Consider visible context rather than position.'
                    return '<PROMPT>Assess the visible street environments as a whole and choose which place looks safer. ' + run.ANSWER + '</PROMPT>'
            args = argparse.Namespace(data=str(root), images=str(root), out=str(root/'search'),
                split_seed=42, seed=1, target_model=str(root), optimizer_model=str(root),
                target_gpu=0, batch_size=8, iterations=2, depth=2)
            with patch.object(run, 'deps', return_value=(scorer, baseline, torch)), \
                 patch.object(run, 'Target', Target), patch.object(run, 'Optimizer', Optimizer), \
                 patch.object(run, 'cost_summary', return_value={}), \
                 contextlib.redirect_stdout(io.StringIO()):
                run.search(args)
                self.assertEqual(reads, ['train.jsonl'])
                self.assertEqual(len(set(seen_rewards)), 150)
                self.assertFalse(set(seen_errors) & set(seen_rewards))
                self.assertTrue((root/'search/search_complete.json').is_file())
                phase[0] = 'validation'
                select = argparse.Namespace(data=str(root), images=str(root), out=str(root/'selection'),
                    search_dir=str(root/'search'), target_model=str(root), target_gpu=0, batch_size=8)
                run.select_val(select)
            selection = json.loads((root/'selection/selection.json').read_text())
            self.assertNotEqual(selection['node_id'], 0)
            self.assertEqual(selection['gain_percentage_points'], 100.0)
            self.assertEqual(reads, ['train.jsonl', 'val.jsonl'])
            self.assertFalse(selection['test_used'])


if __name__ == '__main__':
    unittest.main()
