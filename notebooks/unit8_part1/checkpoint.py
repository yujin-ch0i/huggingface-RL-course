import collections
import os

import numpy as np
import torch


class CheckpointManager:
    """Keeps `last.pt` plus the `keep_best` best checkpoints.

    A checkpoint is scored by the mean return of the last `window` episodes.
    """

    def __init__(self, save_dir, keep_best=5, window=100):
        self.save_dir = save_dir
        self.keep_best = keep_best
        self.window = window
        self.recent_returns = collections.deque(maxlen=window)
        self.best = []  # list of (score, path)
        os.makedirs(save_dir, exist_ok=True)

    def add_episode(self, episodic_return):
        self.recent_returns.append(episodic_return)

    def save(self, agent, step):
        torch.save(agent.state_dict(), os.path.join(self.save_dir, "last.pt"))
        if len(self.recent_returns) < self.window:
            return  # not enough episodes for a reliable score yet
        score = float(np.mean(self.recent_returns))
        if len(self.best) < self.keep_best or score > min(self.best)[0]:
            path = os.path.join(self.save_dir, f"best_step{step}_ret{score:.1f}.pt")
            torch.save(agent.state_dict(), path)
            self.best.append((score, path))
            if len(self.best) > self.keep_best:
                worst = min(self.best)
                self.best.remove(worst)
                os.remove(worst[1])


def load_weights(agent, path, device):
    agent.load_state_dict(torch.load(path, map_location=device))
    print(f"Loaded weights from {path}")
