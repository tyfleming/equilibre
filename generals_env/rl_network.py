import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Tuple

class SpatialAttention(nn.Module):
    """
    Simple spatial self-attention block to allow information routing
    across distant board coordinates.
    """
    num_heads: int = 4
    qkv_features: int = 64

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # x shape: (H*W, C)
        H_W, C = x.shape
        
        # Linear projections
        q = nn.Dense(self.qkv_features, name="q")(x)
        k = nn.Dense(self.qkv_features, name="k")(x)
        v = nn.Dense(C, name="v")(x)
        
        # Split heads: (H*W, num_heads, head_dim)
        head_dim = self.qkv_features // self.num_heads
        q = q.reshape(H_W, self.num_heads, head_dim).swapaxes(0, 1) # (num_heads, H*W, head_dim)
        k = k.reshape(H_W, self.num_heads, head_dim).swapaxes(0, 1) # (num_heads, H*W, head_dim)
        v = v.reshape(H_W, self.num_heads, C // self.num_heads).swapaxes(0, 1) # (num_heads, H*W, v_dim)
        
        # Scaled dot-product attention
        attn_weights = jnp.matmul(q, k.swapaxes(-2, -1)) / jnp.sqrt(head_dim) # (num_heads, H*W, H*W)
        attn_weights = jax.nn.softmax(attn_weights, axis=-1)
        
        # Apply attention to values
        out = jnp.matmul(attn_weights, v) # (num_heads, H*W, v_dim)
        out = out.swapaxes(0, 1).reshape(H_W, C) # (H*W, C)
        
        # Projection and residual
        out = nn.Dense(C, name="out")(out)
        return x + out

class GeneralsPolicyValueNet(nn.Module):
    height: int
    width: int
    features: int = 64

    @nn.compact
    def __call__(self, obs: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        obs shape: (5, H, W)
        Returns:
            logits: (H * W * 4 * 2,) policy action logits
            value: (1,) scalar state value estimate
        """
        # Transpose observation to channels-last: (H, W, 5)
        x = obs.transpose((1, 2, 0))
        
        # 1. CNN Feature Extractor
        x = nn.Conv(features=self.features, kernel_size=(3, 3), padding="SAME")(x)
        x = nn.relu(x)
        x = nn.LayerNorm()(x)
        
        x = nn.Conv(features=self.features, kernel_size=(3, 3), padding="SAME")(x)
        x = nn.relu(x)
        x = nn.LayerNorm()(x)
        
        x = nn.Conv(features=self.features, kernel_size=(3, 3), padding="SAME")(x)
        x = nn.relu(x)
        x = nn.LayerNorm()(x)
        
        # 2. Spatial Attention Layer
        # Flatten spatial dimensions for attention block: (H*W, features)
        x_flat = x.reshape(-1, self.features)
        x_attn = SpatialAttention(num_heads=4, qkv_features=self.features)(x_flat)
        x_attn = nn.LayerNorm()(x_attn)
        x = x_attn.reshape(self.height, self.width, self.features)
        
        # 3. Actor Head (predicts H * W * 4 * 2 actions)
        # Outputs 8 channels representing (4 directions x 2 split choices) at each cell
        actor_conv = nn.Conv(features=8, kernel_size=(1, 1), name="actor_conv")(x) # (H, W, 8)
        logits = actor_conv.reshape(-1) # (H * W * 8,) which is (H * W * 4 * 2,)
        
        # 4. Critic Head (predicts scalar value)
        # Global average pooling of attention features
        pooled = jnp.mean(x_attn, axis=0) # (features,)
        value = nn.Dense(32)(pooled)
        value = nn.relu(value)
        value = nn.Dense(1, name="critic_dense")(value) # (1,)
        
        return logits, value
