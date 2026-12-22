"""Drop-in slot for Agent 2 (replace this file and add weights here).

Standard interface expected by ``arena.py``:
    - ``load_agent(weights_path=None, **kwargs)`` returning an object with:
        - ``name: str`` (optional display name)
        - ``reset()`` (optional, called before each game)
        - ``act(obs) -> (move_id, fire)``
          where ``obs`` is the pilot dict from ``SpaceDuel.observations()``,
          ``move_id`` is an int in ``0..8`` (pilot-local move ID), and
          ``fire`` is a bool.

Until your friend's inference file and weights are added, this placeholder runs
a simple vertical-tracking baseline so you can test ``arena.py`` immediately.
"""

from game_engine import BULLET_H, SHIP_H


class Agent:
    name = "Agent 2 (Tracker Placeholder)"

    def __init__(self, weights_path=None, **_kwargs):
        self.weights_path = weights_path

    def reset(self):
        pass

    def act(self, obs):
        dy = obs["opponent"]["position_m"][1] - obs["agent"]["position_m"][1]
        aligned = abs(dy) < (SHIP_H + BULLET_H) / 2
        move = 0 if aligned else (4 if dy > 0 else 3)
        fire = bool(obs["agent"]["can_fire"] and aligned)
        return move, fire

    __call__ = act


def load_agent(weights_path=None, **kwargs):
    return Agent(weights_path=weights_path, **kwargs)
