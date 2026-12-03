"""CPU tests of the search algorithm and data contract; no GPU models required."""
import contextlib
import io
import unittest

from pa_core import MCTS, Node, partition_train
from run_promptagent import ANSWER, parse_prompt


class CoreTests(unittest.TestCase):
    def test_fixed_reward_disjoint_original_pairs(self):
        rows = [{"pair_id": str(i)} for i in range(500)]
        rows += [{"pair_id": str(i) + "_swap"} for i in range(500)]
        reward, errors = partition_train(rows)
        self.assertEqual(len(reward), 150)
        self.assertEqual(len(errors), 350)
        self.assertFalse({r['pair_id'] for r in reward} & {r['pair_id'] for r in errors})
        self.assertEqual(partition_train(rows), (reward, errors))
        self.assertNotEqual(partition_train(rows, split_seed=43)[0], reward)

    def test_backup_is_cumulative_not_leaf_only(self):
        agent = MCTS('root', .4, lambda *args: [])
        agent.nodes += [Node(1, 0, 1, 'a', .6), Node(2, 1, 2, 'b', .8)]
        agent.backup([0, 1, 2])
        self.assertAlmostEqual(agent.nodes[1].q, 1.4)
        self.assertAlmostEqual(agent.nodes[2].q, .8)
        agent.backup([0, 1])
        self.assertAlmostEqual(agent.nodes[1].q, 1.0)
        self.assertEqual(agent.nodes[0].visits, 2)

    def test_uct_explores_unvisited(self):
        agent = MCTS('root', .5, lambda *args: [])
        parent = agent.nodes[0]
        parent.visits = 3
        child = Node(1, 0, 1, 'a', .7)
        self.assertEqual(agent.uct(parent, child), float('inf'))
        child.visits = 2
        child.returns = [1.0, 1.2]
        self.assertGreater(agent.uct(parent, child), child.q)

    def test_search_width_depth_and_reproducibility(self):
        def expand(node, path, width):
            self.assertEqual(path[0].id, 0)
            self.assertEqual(path[-1].id, node.id)
            return [dict(prompt=f'{node.prompt}-{i}', reward=.5 + .05*i) for i in range(width)]
        def run():
            agent = MCTS('base', .4, expand, seed=3)
            checkpoints = []
            with contextlib.redirect_stdout(io.StringIO()):
                result = agent.run(lambda state: checkpoints.append(state))
            self.assertEqual(len(checkpoints), 10)
            self.assertEqual(agent.nodes[0].visits, 10)
            self.assertTrue(all(len(n.children) in (0, 3) for n in agent.nodes))
            self.assertEqual(max(n.depth for n in agent.nodes), 5)
            self.assertEqual(set(agent.nodes[i].prompt for i in agent.nodes[0].children), {'base-0', 'base-1', 'base-2'})
            self.assertTrue(all(agent.nodes[i].visits > 0 for i in agent.nodes[0].children))
            return result
        self.assertEqual(run(), run())

    def test_no_errors_terminates_without_fake_prompts(self):
        agent = MCTS('base', 1.0, lambda *args: [])
        with contextlib.redirect_stdout(io.StringIO()):
            result = agent.run()
        self.assertEqual(len(result['nodes']), 1)
        self.assertEqual(result['nodes'][0]['terminal_reason'], 'no_expansion')

    def test_prompt_format(self):
        p = 'Compare the visible street scenes and choose the place that appears safer. ' + ANSWER
        self.assertEqual(parse_prompt('<PROMPT>' + p + '</PROMPT>'), p)
        for text in ('No tags', '<PROMPT>Answer with explanation.</PROMPT>', '<PROMPT>' + p):
            with self.assertRaises(ValueError):
                parse_prompt(text)


if __name__ == '__main__':
    unittest.main()
