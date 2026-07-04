import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Any, Tuple

class SpatialAttention(nn.Module):
    """
    Simple spatial self-attention block to allow information routing
    across distant board coordinates.
    """
    num_heads: int = 4
    qkv_features: int = 64
    compute_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # x shape: (..., H*W, C). Keeping leading batch dimensions lets XLA
        # lower the whole rollout/minibatch to batched accelerator kernels.
        H_W, C = x.shape[-2:]
        
        # Linear projections
        q = nn.Dense(self.qkv_features, dtype=self.compute_dtype, name="q")(x)
        k = nn.Dense(self.qkv_features, dtype=self.compute_dtype, name="k")(x)
        v = nn.Dense(C, dtype=self.compute_dtype, name="v")(x)
        
        # Split heads: (H*W, num_heads, head_dim)
        head_dim = self.qkv_features // self.num_heads
        q = q.reshape(*q.shape[:-1], self.num_heads, head_dim).swapaxes(-3, -2)
        k = k.reshape(*k.shape[:-1], self.num_heads, head_dim).swapaxes(-3, -2)
        v = v.reshape(*v.shape[:-1], self.num_heads, C // self.num_heads).swapaxes(-3, -2)
        
        # Scaled dot-product attention
        attn_weights = jnp.matmul(q, k.swapaxes(-2, -1)) / jnp.sqrt(head_dim) # (num_heads, H*W, H*W)
        attn_weights = jax.nn.softmax(attn_weights, axis=-1)
        
        # Apply attention to values
        out = jnp.matmul(attn_weights, v) # (num_heads, H*W, v_dim)
        out = out.swapaxes(-3, -2).reshape(*x.shape[:-2], H_W, C)
        
        # Projection and residual
        out = nn.Dense(C, dtype=self.compute_dtype, name="out")(out)
        return x + out


class DilatedResidualBlock(nn.Module):
    """Accelerator-friendly local message passing on the board grid."""
    features: int
    dilation: int = 1
    separable: bool = False
    compute_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        residual = x
        x = nn.LayerNorm(dtype=self.compute_dtype)(x)
        if self.separable:
            x = nn.Conv(
                features=self.features,
                kernel_size=(3, 3),
                padding="SAME",
                kernel_dilation=(self.dilation, self.dilation),
                feature_group_count=self.features,
                use_bias=False,
                dtype=self.compute_dtype,
            )(x)
            x = nn.Conv(
                features=self.features,
                kernel_size=(1, 1),
                use_bias=False,
                dtype=self.compute_dtype,
            )(x)
        else:
            # One dense convolution generally fuses better than depthwise plus
            # pointwise kernels, especially for these small board dimensions.
            x = nn.Conv(
                features=self.features,
                kernel_size=(3, 3),
                padding="SAME",
                kernel_dilation=(self.dilation, self.dilation),
                use_bias=False,
                dtype=self.compute_dtype,
            )(x)
        x = nn.gelu(x)
        return residual + x

class GeneralsPolicyValueNet(nn.Module):
    height: int
    width: int
    features: int = 48
    attention: str = "axial"
    trunk: str = "residual"
    compute_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, obs: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        obs shape: (..., 5, H, W)
        Returns:
            logits: (H * W * 4 * 2,) policy action logits
            value: (1,) scalar state value estimate
        """
        # Transpose observation to channels-last: (H, W, 5)
        x = jnp.moveaxis(obs, -3, -1)
        
        # 1. CNN feature extractor. Dilations 1/2/4 spread information up to
        # 15 cells in each dimension with linear grid cost.
        if self.trunk in ("residual", "separable"):
            x = nn.Conv(
                features=self.features,
                kernel_size=(3, 3),
                padding="SAME",
                name="input_conv",
                dtype=self.compute_dtype,
            )(x)
            x = nn.gelu(x)
            for dilation in (1, 2, 4):
                x = DilatedResidualBlock(
                    features=self.features,
                    dilation=dilation,
                    separable=self.trunk == "separable",
                    compute_dtype=self.compute_dtype,
                    name=f"residual_d{dilation}",
                )(x)
        elif self.trunk == "legacy":
            # Original parameter layout for loading existing checkpoints.
            for _ in range(3):
                x = nn.Conv(
                    features=self.features,
                    kernel_size=(3, 3),
                    padding="SAME",
                    dtype=self.compute_dtype,
                )(x)
                x = nn.relu(x)
                x = nn.LayerNorm(dtype=self.compute_dtype)(x)
        else:
            raise ValueError(f"Unknown convolution trunk: {self.trunk}")
        
        # 2. Spatial mixer. Axial attention reduces attention memory/compute
        # from O((H*W)^2) to O(H*W*(H+W)) while preserving global reach.
        batch_shape = x.shape[:-3]
        if self.attention == "global":
            tokens = x.reshape(*batch_shape, self.height * self.width, self.features)
            # Keep legacy module names so existing global-attention checkpoints
            # remain loadable with --attention global.
            tokens = SpatialAttention(
                num_heads=4,
                qkv_features=self.features,
                compute_dtype=self.compute_dtype,
            )(tokens)
            x = tokens.reshape(*batch_shape, self.height, self.width, self.features)
        elif self.attention == "axial":
            x = SpatialAttention(
                num_heads=4,
                qkv_features=self.features,
                compute_dtype=self.compute_dtype,
                name="row_attention",
            )(x)
            x = x.swapaxes(-3, -2)
            x = SpatialAttention(
                num_heads=4,
                qkv_features=self.features,
                compute_dtype=self.compute_dtype,
                name="column_attention",
            )(x)
            x = x.swapaxes(-3, -2)
        elif self.attention != "none":
            raise ValueError(f"Unknown attention mode: {self.attention}")
        x = nn.LayerNorm(dtype=self.compute_dtype)(x)
        
        # 3. Actor Head (predicts H * W * 4 * 2 actions)
        # Outputs 8 channels representing (4 directions x 2 split choices) at each cell
        actor_conv = nn.Conv(
            features=8,
            kernel_size=(1, 1),
            dtype=self.compute_dtype,
            name="actor_conv",
        )(x)
        logits = actor_conv.reshape(*batch_shape, self.height * self.width * 8)
        
        # 4. Critic Head (predicts scalar value)
        # Global average pooling of attention features
        pooled = jnp.mean(x, axis=(-3, -2))
        value = nn.Dense(32, dtype=self.compute_dtype)(pooled)
        value = nn.relu(value)
        value = nn.Dense(1, dtype=self.compute_dtype, name="critic_dense")(value)
        
        # PPO ratios, value targets and entropy remain float32 for stability.
        return logits.astype(jnp.float32), value.astype(jnp.float32)


class GeneralsRecurrentPolicyValueNet(nn.Module):
    height: int
    width: int
    features: int = 48
    compute_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, carry_state: jnp.ndarray, obs: jnp.ndarray) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]:
        """
        carry_state shape: (..., H, W, features) (recurrent GRU state)
        obs shape: (..., 5, H, W)
        Returns:
            new_carry_state: (..., H, W, features)
            logits: (H * W * 8,) policy action logits
            value: (1,) scalar state value estimate
        """
        # Feature extraction
        x = jnp.moveaxis(obs, -3, -1)  # transpose to channels-last: (H, W, 5)
        x = nn.Conv(
            features=self.features,
            kernel_size=(3, 3),
            padding="SAME",
            name="input_conv",
            dtype=self.compute_dtype
        )(x)
        x = nn.gelu(x)
        
        # ConvGRU Cell
        # Update gate
        update_gate = nn.Conv(
            features=self.features,
            kernel_size=(3, 3),
            padding="SAME",
            name="update_gate",
            dtype=self.compute_dtype
        )(jnp.concatenate([x, carry_state], axis=-1))
        update_gate = nn.sigmoid(update_gate)
        
        # Reset gate
        reset_gate = nn.Conv(
            features=self.features,
            kernel_size=(3, 3),
            padding="SAME",
            name="reset_gate",
            dtype=self.compute_dtype
        )(jnp.concatenate([x, carry_state], axis=-1))
        reset_gate = nn.sigmoid(reset_gate)
        
        # Candidate memory
        candidate = nn.Conv(
            features=self.features,
            kernel_size=(3, 3),
            padding="SAME",
            name="candidate_conv",
            dtype=self.compute_dtype
        )(jnp.concatenate([x, reset_gate * carry_state], axis=-1))
        candidate = nn.tanh(candidate)
        
        # Next state
        next_state = (1.0 - update_gate) * carry_state + update_gate * candidate
        
        # Axial spatial attention on recurrent state
        attn = SpatialAttention(
            num_heads=4,
            qkv_features=self.features,
            compute_dtype=self.compute_dtype,
            name="row_attention",
        )(next_state)
        attn = attn.swapaxes(-3, -2)
        attn = SpatialAttention(
            num_heads=4,
            qkv_features=self.features,
            compute_dtype=self.compute_dtype,
            name="column_attention",
        )(attn)
        attn = attn.swapaxes(-3, -2)
        attn = nn.LayerNorm(dtype=self.compute_dtype)(attn)
        
        # Actor Head
        actor_conv = nn.Conv(
            features=8,
            kernel_size=(1, 1),
            dtype=self.compute_dtype,
            name="actor_conv",
        )(attn)
        logits = actor_conv.reshape(*x.shape[:-3], self.height * self.width * 8)
        
        # Critic Head
        pooled = jnp.mean(attn, axis=(-3, -2))
        value = nn.Dense(32, dtype=self.compute_dtype)(pooled)
        value = nn.relu(value)
        value = nn.Dense(1, dtype=self.compute_dtype, name="critic_dense")(value)
        
        if self.is_initializing():
            dummy_option = jnp.zeros(x.shape[:-3], dtype=jnp.int32)
            _ = self.dynamics_model(next_state, dummy_option)
            _ = self.project(next_state)
            
        return next_state, (logits.astype(jnp.float32), value.astype(jnp.float32))

    @nn.compact
    def project(self, state: jnp.ndarray) -> jnp.ndarray:
        """
        Projects hidden state into lower dimensional representation for SimSiam.
        """
        pooled = jnp.mean(state, axis=(-3, -2))
        x = nn.Dense(64, dtype=self.compute_dtype, name="proj_dense1")(pooled)
        x = nn.gelu(x)
        x = nn.Dense(32, dtype=self.compute_dtype, name="proj_dense2")(x)
        return x

    @nn.compact
    def dynamics_model(self, state: jnp.ndarray, option_idx: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Dynamics network predicting transition hidden states and reward prefix targets.
        """
        option_oh = jax.nn.one_hot(option_idx, 4)
        option_spatial = jnp.broadcast_to(
            option_oh[..., None, None, :],
            (*state.shape[:-1], 4)
        )
        joint = jnp.concatenate([state, option_spatial], axis=-1)
        
        x = nn.Conv(
            features=self.features,
            kernel_size=(3, 3),
            padding="SAME",
            name="dyn_conv1",
            dtype=self.compute_dtype
        )(joint)
        x = nn.gelu(x)
        
        next_state_pred = nn.Conv(
            features=self.features,
            kernel_size=(3, 3),
            padding="SAME",
            name="dyn_conv2",
            dtype=self.compute_dtype
        )(x)
        
        pooled = jnp.mean(next_state_pred, axis=(-3, -2))
        reward_pred = nn.Dense(16, dtype=self.compute_dtype, name="dyn_reward_dense1")(pooled)
        reward_pred = nn.gelu(reward_pred)
        reward_pred = nn.Dense(1, dtype=self.compute_dtype, name="dyn_reward_dense2")(reward_pred)
        
        return next_state_pred, reward_pred.squeeze(-1)
