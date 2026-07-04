"""Backward-compatible wrapper for the retired POMCP API.

Training uses :mod:`generals_env.efficientzero_search` directly. This wrapper
keeps older callers working without authoritative-state lookahead.
"""

from typing import Any

import jax.numpy as jnp

from generals_env.efficientzero_search import EfficientZeroSearch


class POMCPSearch:
    def __init__(self, env: Any, net: Any, option_space: Any):
        self.env = env
        self.net = net
        self.option_space = option_space

    def search(
        self,
        key,
        state,
        obs_grid,
        action_mask,
        params,
        belief,
        player_idx,
        K=4,
        depth=4,
        opponent_params=None,
    ):
        del state, belief, player_idx, opponent_params
        carry = jnp.zeros(
            (self.env.height, self.env.width, self.net.features),
            dtype=jnp.float32,
        )
        latent, (logits, value) = self.net.apply(params, carry, obs_grid)
        candidates, policy, _ = EfficientZeroSearch(self.net).search(
            params, latent, logits, value, action_mask, key, K, depth
        )
        composite = candidates[jnp.argmax(policy)]
        return composite // (self.env.height * self.env.width * 8)
