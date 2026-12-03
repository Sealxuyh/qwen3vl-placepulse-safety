import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from repro.verify_results import ROOT, read_predictions, check_split
from repro.run import RUNS, runner_path, build_commands


class SubmissionTests(unittest.TestCase):
    def test_duplicate_ids_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'p.csv'
            p.write_text('pair_id,label,pred,pred_swapped,correct,consistent\nx,A,A,B,1,1\nx,A,A,B,1,1\n')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                read_predictions(p)

    def test_bad_correctness_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'p.csv'
            p.write_text('pair_id,label,pred,pred_swapped,correct,consistent\nx,A,B,A,1,1\n')
            with self.assertRaisesRegex(ValueError, 'correctness'):
                read_predictions(p)

    def test_bad_split_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.jsonl';p.write_text('{"pair_id":"x"}\n')
            with self.assertRaisesRegex(ValueError, '5603'):
                check_split(p)

    def test_historical_runner_hashes(self):
        for name, policy in RUNS.values():
            m=json.loads((ROOT/'results/prompt_opt'/name/'manifest.json').read_text())
            self.assertEqual(hashlib.sha256(runner_path(policy).read_bytes()).hexdigest(), m['runner_sha256'])

    def test_source_hashes(self):
        for rel, digest in json.loads((ROOT/'repro/frozen_sources.json').read_text()).items():
            self.assertEqual(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest(), digest)

    def test_shared_self_optimizer_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=argparse.Namespace(stage='search', data=Path('/data'), images=Path('/images'),
                target_model=Path('/model 8'), optimizer_model=None, optimizer='8',seed=2,
                gpus='0',out=Path(tmp),frozen=ROOT/'results/prompt_opt/frozen_test_prompts')
            commands, env=build_commands(args)
            self.assertEqual(commands[0][commands[0].index('--optimizer-gpus')+1], '0')
            self.assertEqual(commands[0][commands[0].index('--optimizer-model')+1], '/model 8')
            self.assertEqual(env['HF_HUB_OFFLINE'], '1')
            (Path(tmp)/'pa8_s2_retry').mkdir()
            with self.assertRaisesRegex(ValueError, 'Output exists'):
                build_commands(args)


if __name__ == '__main__':
    unittest.main()
