"""One pilot for either side of Space Duel."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical

from game_engine import (
    BULLET_H, BULLET_W, COOLDOWN_S, FPS, HEIGHT, HP, HUD, MAG, N_MOVES,
    RELOAD_S, RESERVE, ROUND_TICKS, SHIP_H, SHIP_W, WIDTH, X_RANGE, Y_RANGE,
)

OBS_DIM = 28


def encode_obs(obs):
    """Convert a SpaceDuel dict observation into a 28-float pilot-local vector."""
    if not isinstance(obs, dict):
        return np.asarray(obs, dtype=np.float32)

    me, enemy = obs["agent"], obs["opponent"]
    direction = 1 if me["color"] == "yellow" else -1
    mx, my = me["position_m"]
    ex, ey = enemy["position_m"]
    local_x = mx if direction == 1 else WIDTH - SHIP_W - mx

    vec = np.zeros(OBS_DIM, dtype=np.float32)
    vec[:15] = (
        local_x / X_RANGE, (my - HUD) / Y_RANGE,
        direction * (ex - mx) / WIDTH, (ey - my) / Y_RANGE, enemy["velocity_mps"][1] / FPS,
        me["hp"] / HP, enemy["hp"] / HP,
        me["ammo_in_magazine"] / MAG, me["reserve_ammo"] / RESERVE,
        enemy["ammo_in_magazine"] / MAG, enemy["reserve_ammo"] / RESERVE,
        me["cooldown_remaining_s"] / COOLDOWN_S, me["reload_remaining_s"] / RELOAD_S,
        enemy["cooldown_remaining_s"] / COOLDOWN_S, enemy["reload_remaining_s"] / RELOAD_S,
    )
    i = 15
    for bullet in obs["bullets"]:
        if bullet["owner"] != enemy["color"]:
            continue
        bx, by = bullet["position_m"]
        dx = direction * (bx + BULLET_W / 2 - mx - SHIP_W / 2)
        if dx <= -(SHIP_W + BULLET_W) / 2:
            continue
        dy = by + BULLET_H / 2 - my - SHIP_H / 2
        if i + 3 <= 27:
            vec[i:i + 3] = (dx / WIDTH, dy / HEIGHT, 1.0)
            i += 3
    vec[27] = obs["time_remaining_s"] / (ROUND_TICKS / FPS)
    return vec


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(OBS_DIM, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        self.move = nn.Linear(64, N_MOVES) # Categorical Distribution
        self.fire = nn.Linear(64, 1) # Firing Distribution
 
    def forward(self, x):
        h = self.body(x)
        move = Categorical(logits=self.move(h))
        fire = Bernoulli(logits=self.fire(h).squeeze(-1))
        return move, fire

    @torch.no_grad()
    def act(self, obs, can_fire):
        """Sample (move_id, fire) for one ship or a list of ships."""
        if isinstance(obs, dict):
            arr = encode_obs(obs)
        elif isinstance(obs, (list, tuple)) and obs and isinstance(obs[0], dict):
            arr = np.stack([encode_obs(o) for o in obs])
        else:
            arr = np.asarray(obs, dtype=np.float32)
        x = torch.as_tensor(arr, dtype=torch.float32)
        move, fire = self(x)
        moves = move.sample()
        shots = fire.sample().bool() & torch.as_tensor(can_fire, dtype=torch.bool)
        if x.ndim == 1:
            return moves.item(), shots.item()
        return list(zip(moves.tolist(), shots.tolist()))
