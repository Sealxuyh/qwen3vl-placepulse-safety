"""PromptAgent-style MCTS, independent of torch and the model interface.

Selection: UCT. Expansion: error-conditioned prompt revisions (callback).
Simulation: repeatedly expand and choose highest immediate reward.
Backup: mean of cumulative future-reward sums, NOT mean immediate accuracy.
Terminal: maximum depth, or no valid expansion. Optional paper early-stop
heuristics are deliberately not used (see README).
"""
from dataclasses import asdict, dataclass, field
import math
import random


@dataclass
class Node:
    id: int
    parent: int | None
    depth: int
    prompt: str
    reward: float
    children: list = field(default_factory=list)
    visits: int = 0
    returns: list = field(default_factory=list)
    reflection: str = ""
    error_ids: list = field(default_factory=list)
    terminal_reason: str = ""

    @property
    def q(self):
        return sum(self.returns) / len(self.returns) if self.returns else 0.0


class MCTS:
    def __init__(self, prompt, reward, expand, *, seed=1, iterations=10,
                 width=3, depth=5, exploration=2.5):
        self.nodes = [Node(0, None, 0, prompt, reward)]
        self.expand_callback = expand
        self.rng = random.Random(seed)
        self.iterations, self.width, self.depth = iterations, width, depth
        self.exploration = exploration
        self.paths = []

    def choose(self, ids, key):
        scores = {i: key(self.nodes[i]) for i in ids}
        best = max(scores.values())
        return self.rng.choice([i for i in ids if scores[i] == best])

    def uct(self, parent, child):
        if child.visits == 0:
            return float("inf")
        return child.q + self.exploration * math.sqrt(math.log(max(parent.visits, 1)) / child.visits)

    def terminal(self, node):
        return node.depth >= self.depth or bool(node.terminal_reason)

    def backup(self, path):
        value = 0.0
        for i in reversed(path):
            node = self.nodes[i]
            value += node.reward
            node.visits += 1
            node.returns.append(value)

    def run(self, checkpoint=lambda state: None):
        for iteration in range(self.iterations):
            path = [0]
            # Selection follows existing children using UCT until a leaf.
            while self.nodes[path[-1]].children and not self.terminal(self.nodes[path[-1]]):
                parent = self.nodes[path[-1]]
                path.append(self.choose(parent.children, lambda child: self.uct(parent, child)))
            # Expansion and greedy lookahead simulation.
            while not self.terminal(self.nodes[path[-1]]):
                parent = self.nodes[path[-1]]
                children = self.expand_callback(parent, [self.nodes[i] for i in path], self.width)
                if not children:
                    parent.terminal_reason = "no_expansion"
                    break
                for child in children:
                    node = Node(len(self.nodes), parent.id, parent.depth + 1, **child)
                    self.nodes.append(node)
                    parent.children.append(node.id)
                path.append(self.choose(parent.children, lambda child: child.reward))
            self.backup(path)
            self.paths.append(path)
            checkpoint(self.state())
            print(f"MCTS iteration {iteration+1}/{self.iterations}: path={path}; nodes={len(self.nodes)}", flush=True)
        return self.state()

    def state(self):
        return {"nodes": [dict(asdict(n), q=n.q) for n in self.nodes], "paths": self.paths,
                "settings": dict(iterations=self.iterations, width=self.width, depth=self.depth,
                                 exploration=self.exploration, stopping="depth_only")}


def partition_train(rows, *, reward_size=150, split_seed=42):
    original = [r for r in rows if not r["pair_id"].endswith("_swap")]
    ids = [r["pair_id"] for r in original]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate original train pair IDs")
    if len(original) < reward_size + 5:
        raise ValueError("Not enough original training pairs")
    reward_ids = set(random.Random(split_seed).sample(ids, reward_size))
    return ([r for r in original if r["pair_id"] in reward_ids],
            [r for r in original if r["pair_id"] not in reward_ids])
