"""Actor-Critic Neural Network Architecture for 1v1 Bomberman.

Residual CNN for spatial grid representations fused with scalar state embeddings
into MultiDiscrete action distributions (movement: 5, bomb: 2) and scalar value function.
"""

from __future__ import annotations
from collections import OrderedDict
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from bomberman_rl.rl.observation import SPATIAL_CHANNELS, SCALAR_DIM

CRITIC_PRIVILEGED_DIM: int = 4

# Action indices of the two heads.
MOVE_NOOP = 0
BOMB_NONE = 0
BOMB_PLACE = 1


class ActionEntropy:
    """Encapsulates movement and bomb entropy with custom head weighting."""

    def __init__(self, move_entropy: torch.Tensor, bomb_entropy: torch.Tensor) -> None:
        self.move = move_entropy
        self.bomb = bomb_entropy

    def weighted_loss(self, coef_move: float = 0.005, coef_bomb: float = 0.01) -> torch.Tensor:
        return -(coef_move * self.move.mean() + coef_bomb * self.bomb.mean())

    def mean(self) -> torch.Tensor:
        return (self.move + self.bomb).mean()

    def __add__(self, other: Any) -> torch.Tensor:
        return (self.move + self.bomb) + other

    def __radd__(self, other: Any) -> torch.Tensor:
        return other + (self.move + self.bomb)

    def __mul__(self, other: Any) -> torch.Tensor:
        return (self.move + self.bomb) * other

    def __rmul__(self, other: Any) -> torch.Tensor:
        return other * (self.move + self.bomb)

    def __neg__(self) -> torch.Tensor:
        return -(self.move + self.bomb)

    def __sub__(self, other: Any) -> torch.Tensor:
        return (self.move + self.bomb) - other

    def __rsub__(self, other: Any) -> torch.Tensor:
        return other - (self.move + self.bomb)


class ResidualBlock(nn.Module):
    """Residual convolutional block with 3x3 convs, GroupNorm, and ReLU."""

    def __init__(self, channels: int = 64, num_groups: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(num_groups, channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.relu(out + residual)
        return out


class ActorCriticNetwork(nn.Module):
    """Residual CNN + Scalar MLP Fusion Actor-Critic Network.

    Processes SPATIAL_CHANNELS-channel 9x9 spatial grid features through 3x3 residual blocks
    and SCALAR_DIM-dim normalized scalar stats, fused into movement and bomb action heads
    and a state-value critic head.

    The four privileged bits (CRITIC_PRIVILEGED_DIM) enter through ``bit_proj``, a bias-free linear map added
    to the scalar branch's activations before fusion. ``bit_proj`` is zero-initialised, and ``bits=None`` is
    equivalent to all-zero bits, so a network with untouched ``bit_proj`` ignores the bits entirely.
    """

    def __init__(
        self,
        spatial_channels: int = SPATIAL_CHANNELS,
        scalar_dim: int = SCALAR_DIM,
        num_res_blocks: int = 2,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.spatial_channels = spatial_channels
        self.scalar_dim = scalar_dim

        # Spatial Trunk
        self.conv_in = nn.Conv2d(spatial_channels, 64, kernel_size=3, padding=1)
        self.res_blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(num_res_blocks)])

        # Spatial reduction via 1x1 conv to 16 channels
        self.conv_1x1 = nn.Conv2d(64, 16, kernel_size=1)
        self.spatial_flatten = nn.Flatten()
        # 16 * 9 * 9 = 1296 features

        # Scalar Trunk
        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim, 64),
            nn.ReLU(inplace=True),
        )

        # Fusion Core
        self.fusion_fc1 = nn.Linear(1296 + 64, hidden_dim)  # 1360 -> 256
        self.fusion_fc2 = nn.Linear(hidden_dim, hidden_dim)  # 256 -> 256

        # Heads
        self.movement_head = nn.Linear(hidden_dim, 5)  # NOOP, UP, DOWN, LEFT, RIGHT
        self.bomb_head = nn.Linear(hidden_dim, 2)      # NO_BOMB, PLACE_BOMB
        self.critic_head = nn.Linear(hidden_dim, 1)    # V(s)

        self._init_weights()

        # Privileged-bit input to the scalar branch, created after weight initialisation so it stays at zero
        self.bit_proj = nn.Linear(CRITIC_PRIVILEGED_DIM, self.scalar_mlp[0].out_features, bias=False)
        nn.init.zeros_(self.bit_proj.weight)

    def load_state_dict(self, state_dict: Any, strict: bool = True, assign: bool = False) -> Any:
        """Load a state dict; a dict without ``bit_proj.weight`` leaves that weight at zero.

        Only the bit-input key may be absent; every other missing or unexpected key is handled as usual.
        """
        key = "bit_proj.weight"
        if key not in state_dict:
            patched = OrderedDict(state_dict)
            patched[key] = torch.zeros_like(self.bit_proj.weight)
            metadata = getattr(state_dict, "_metadata", None)
            if metadata is not None:
                patched._metadata = metadata
            state_dict = patched
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Output heads specific gain initialization
        nn.init.orthogonal_(self.movement_head.weight, gain=0.01)
        nn.init.orthogonal_(self.bomb_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)

        # Bomb head bias initialization: [1.0, -1.0] (~88% NO_BOMB, ~12% PLACE_BOMB)
        with torch.no_grad():
            self.bomb_head.bias.copy_(torch.tensor([1.0, -1.0]))

    def extract_features(
        self, spatial: torch.Tensor, scalars: torch.Tensor, bits: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Fuse spatial convolutional representation and scalar embedding (plus the bit input, if given)."""
        x_spatial = F.relu(self.conv_in(spatial))
        x_spatial = self.res_blocks(x_spatial)
        x_spatial = F.relu(self.conv_1x1(x_spatial))
        flat_spatial = self.spatial_flatten(x_spatial)

        flat_scalar = self.scalar_mlp(scalars)
        if bits is not None:
            flat_scalar = flat_scalar + self.bit_proj(bits)

        fused = torch.cat([flat_spatial, flat_scalar], dim=-1)
        h = F.relu(self.fusion_fc1(fused))
        h = F.relu(self.fusion_fc2(h))
        return h

    def forward(
        self,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        bits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute unmasked movement logits, bomb logits, and critic state value.

        ``bits`` is the optional ``[B, CRITIC_PRIVILEGED_DIM]`` privileged-bit input; ``None`` equals zeros.
        """
        h = self.extract_features(spatial, scalars, bits)
        move_logits = self.movement_head(h)
        bomb_logits = self.bomb_head(h)
        values = self.critic_head(h).squeeze(-1)
        return move_logits, bomb_logits, values

    @staticmethod
    def _as_bits(bits: torch.Tensor | np.ndarray | None, device: torch.device) -> torch.Tensor | None:
        """Coerce an optional bit input to a float32 ``[B, CRITIC_PRIVILEGED_DIM]`` tensor on ``device``."""
        if bits is None:
            return None
        if not isinstance(bits, torch.Tensor):
            bits = torch.as_tensor(bits, dtype=torch.float32, device=device)
        else:
            bits = bits.to(device=device, dtype=torch.float32)
        return bits.unsqueeze(0) if bits.dim() == 1 else bits

    def _masked_head_logits(
        self,
        move_logits: torch.Tensor,
        bomb_logits: torch.Tensor,
        move_mask: torch.Tensor | np.ndarray | None,
        bomb_mask: torch.Tensor | np.ndarray | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the environment masks and the placement coupling to the raw head logits.

        Illegal actions are filled with -1e8. PLACE_BOMB is legal only where NOOP is also a legal move,
        because a placing decision holds position. A ``None`` mask means every action is legal.
        """
        device = move_logits.device
        if move_mask is not None:
            move_mask = torch.as_tensor(move_mask, dtype=torch.bool, device=device)
            if move_mask.dim() == 1:
                move_mask = move_mask.unsqueeze(0)
            move_logits = move_logits.masked_fill(~move_mask, -1e8)

        bomb_allowed: torch.Tensor | None = None
        if bomb_mask is not None:
            bomb_allowed = torch.as_tensor(bomb_mask, dtype=torch.bool, device=device)
            if bomb_allowed.dim() == 1:
                bomb_allowed = bomb_allowed.unsqueeze(0)

        if move_mask is not None:
            if bomb_allowed is None:
                bomb_allowed = torch.ones(move_mask.shape[0], 2, dtype=torch.bool, device=device)
            else:
                bomb_allowed = bomb_allowed.clone()
            bomb_allowed[:, BOMB_PLACE] &= move_mask[:, MOVE_NOOP]

        if bomb_allowed is not None:
            bomb_logits = bomb_logits.masked_fill(~bomb_allowed, -1e8)

        return move_logits, bomb_logits

    @staticmethod
    def _move_logits_given_bomb(move_logits: torch.Tensor, bomb_act: torch.Tensor) -> torch.Tensor:
        """Move logits conditioned on the bomb action: a placing row may only choose NOOP."""
        not_noop = torch.arange(move_logits.shape[-1], device=move_logits.device) != MOVE_NOOP
        return move_logits.masked_fill((bomb_act == BOMB_PLACE).unsqueeze(-1) & not_noop, -1e8)

    def get_action(
        self,
        spatial: torch.Tensor | np.ndarray,
        scalars: torch.Tensor | np.ndarray,
        move_mask: torch.Tensor | np.ndarray | None = None,
        bomb_mask: torch.Tensor | np.ndarray | None = None,
        deterministic: bool = False,
        deterministic_move: bool | None = None,
        bits: torch.Tensor | np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Sample actions under optional action masks and return probabilities and values.

        The bomb action is drawn first and the move is drawn from the distribution conditioned on it:
        a PLACE_BOMB decision always carries NOOP, and PLACE_BOMB is only possible where NOOP is legal.
        The returned log-probability is ``log P(bomb) + log P(move | bomb)``. ``deterministic`` takes the
        argmax of both heads; ``deterministic_move`` overrides that for the move head only (``None``
        follows ``deterministic``). ``action_probs["move"]`` is the unconditional masked move
        distribution and ``action_probs["bomb"]`` is the coupled bomb distribution. ``bits`` is the optional
        privileged-bit input of the acting seat (``None`` equals zeros).
        """
        device = self.movement_head.weight.device

        if not isinstance(spatial, torch.Tensor):
            spatial = torch.as_tensor(spatial, dtype=torch.float32, device=device)
        else:
            spatial = spatial.to(device=device, dtype=torch.float32)

        if not isinstance(scalars, torch.Tensor):
            scalars = torch.as_tensor(scalars, dtype=torch.float32, device=device)
        else:
            scalars = scalars.to(device=device, dtype=torch.float32)

        if spatial.dim() == 3:
            spatial = spatial.unsqueeze(0)
        if scalars.dim() == 1:
            scalars = scalars.unsqueeze(0)

        move_logits, bomb_logits, values = self.forward(spatial, scalars, self._as_bits(bits, device))
        move_logits, bomb_logits = self._masked_head_logits(move_logits, bomb_logits, move_mask, bomb_mask)

        move_dist = Categorical(logits=move_logits)
        bomb_dist = Categorical(logits=bomb_logits)

        bomb_act = torch.argmax(bomb_logits, dim=-1) if deterministic else bomb_dist.sample()

        cond_move_logits = self._move_logits_given_bomb(move_logits, bomb_act)
        cond_move_dist = Categorical(logits=cond_move_logits)
        greedy_move = deterministic if deterministic_move is None else deterministic_move
        move_act = torch.argmax(cond_move_logits, dim=-1) if greedy_move else cond_move_dist.sample()

        log_probs = bomb_dist.log_prob(bomb_act) + cond_move_dist.log_prob(move_act)
        actions = torch.stack([move_act, bomb_act], dim=-1)

        action_probs = {
            "move": move_dist.probs,
            "bomb": bomb_dist.probs,
        }

        return actions, log_probs, values, action_probs

    def evaluate_actions(
        self,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        actions: torch.Tensor,
        move_mask: torch.Tensor | None = None,
        bomb_mask: torch.Tensor | None = None,
        bits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute action log probabilities, entropy, and state values for PPO updates.

        The log-probability is that of the stored bomb action plus that of the stored move under the move
        distribution conditioned on the stored bomb action, matching ``get_action``. The move entropy is
        that of the unconditional masked move distribution; the bomb entropy is that of the coupled bomb
        distribution. ``bits`` is the optional privileged-bit input (``None`` equals zeros).
        """
        device = self.movement_head.weight.device
        spatial = spatial.to(device=device, dtype=torch.float32)
        scalars = scalars.to(device=device, dtype=torch.float32)
        actions = actions.to(device=device)

        move_logits, bomb_logits, values = self.forward(spatial, scalars, self._as_bits(bits, device))
        move_logits, bomb_logits = self._masked_head_logits(move_logits, bomb_logits, move_mask, bomb_mask)

        move_dist = Categorical(logits=move_logits)
        bomb_dist = Categorical(logits=bomb_logits)

        move_act = actions[..., 0]
        bomb_act = actions[..., 1]

        cond_move_dist = Categorical(logits=self._move_logits_given_bomb(move_logits, bomb_act))
        log_probs = bomb_dist.log_prob(bomb_act) + cond_move_dist.log_prob(move_act)
        entropy = ActionEntropy(move_dist.entropy(), bomb_dist.entropy())

        return log_probs, entropy, values

    def get_value(
        self,
        spatial: torch.Tensor | np.ndarray,
        scalars: torch.Tensor | np.ndarray,
        bits: torch.Tensor | np.ndarray | None = None,
    ) -> torch.Tensor:
        """Compute scalar state values (``bits`` is the optional privileged-bit input; ``None`` equals zeros)."""
        device = self.critic_head.weight.device
        if not isinstance(spatial, torch.Tensor):
            spatial = torch.as_tensor(spatial, dtype=torch.float32, device=device)
        else:
            spatial = spatial.to(device=device, dtype=torch.float32)

        if not isinstance(scalars, torch.Tensor):
            scalars = torch.as_tensor(scalars, dtype=torch.float32, device=device)
        else:
            scalars = scalars.to(device=device, dtype=torch.float32)

        if spatial.dim() == 3:
            spatial = spatial.unsqueeze(0)
        if scalars.dim() == 1:
            scalars = scalars.unsqueeze(0)

        h = self.extract_features(spatial, scalars, self._as_bits(bits, device))
        return self.critic_head(h).squeeze(-1)


class CriticNetwork(nn.Module):
    """Residual CNN + Scalar MLP Fusion Critic Network with Privileged Inputs.

    Processes SPATIAL_CHANNELS spatial features and (SCALAR_DIM + CRITIC_PRIVILEGED_DIM) scalar features
    into a scalar state-value estimate V(s) = critic_head(h) + bit_head(critic_bits). ``bit_head`` is a
    bias-free linear map from the privileged bits straight to the value, initialised to zero.
    """

    def __init__(
        self,
        spatial_channels: int = SPATIAL_CHANNELS,
        scalar_dim: int = SCALAR_DIM + CRITIC_PRIVILEGED_DIM,
        num_res_blocks: int = 2,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.spatial_channels = spatial_channels
        self.scalar_dim = scalar_dim

        # Spatial Trunk
        self.conv_in = nn.Conv2d(spatial_channels, 64, kernel_size=3, padding=1)
        self.res_blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(num_res_blocks)])

        # Spatial reduction via 1x1 conv to 16 channels
        self.conv_1x1 = nn.Conv2d(64, 16, kernel_size=1)
        self.spatial_flatten = nn.Flatten()
        # 16 * 9 * 9 = 1296 features

        # Scalar Trunk
        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim, 64),
            nn.ReLU(inplace=True),
        )

        # Fusion Core
        self.fusion_fc1 = nn.Linear(1296 + 64, hidden_dim)
        self.fusion_fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Head
        self.critic_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

        # Direct privileged-bit path to V, created after weight initialisation so it stays at zero
        self.bit_head = nn.Linear(CRITIC_PRIVILEGED_DIM, 1, bias=False)
        nn.init.zeros_(self.bit_head.weight)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)

    def extract_features(
        self, spatial: torch.Tensor, scalars: torch.Tensor, critic_bits: torch.Tensor
    ) -> torch.Tensor:
        """Fuse spatial convolutional representation and combined scalar embedding."""
        x_spatial = F.relu(self.conv_in(spatial))
        x_spatial = self.res_blocks(x_spatial)
        x_spatial = F.relu(self.conv_1x1(x_spatial))
        flat_spatial = self.spatial_flatten(x_spatial)

        full_scalars = torch.cat([scalars, critic_bits], dim=-1)
        flat_scalar = self.scalar_mlp(full_scalars)

        fused = torch.cat([flat_spatial, flat_scalar], dim=-1)
        h = F.relu(self.fusion_fc1(fused))
        h = F.relu(self.fusion_fc2(h))
        return h

    def forward(
        self,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        critic_bits: torch.Tensor,
    ) -> torch.Tensor:
        """Compute state value V(s) = critic_head(h) + bit_head(critic_bits)."""
        if (
            type(spatial) is torch.Tensor
            and spatial.dim() == 4
            and type(scalars) is torch.Tensor
            and scalars.dim() == 2
            and type(critic_bits) is torch.Tensor
            and critic_bits.dim() == 2
        ):
            device = self.critic_head.weight.device
            if spatial.device != device or spatial.dtype != torch.float32:
                spatial = spatial.to(device=device, dtype=torch.float32)
            if scalars.device != device or scalars.dtype != torch.float32:
                scalars = scalars.to(device=device, dtype=torch.float32)
            if critic_bits.device != device or critic_bits.dtype != torch.float32:
                critic_bits = critic_bits.to(device=device, dtype=torch.float32)
            h = self.extract_features(spatial, scalars, critic_bits)
            return self.critic_head(h).squeeze(-1) + self.bit_head(critic_bits).squeeze(-1)

        device = self.critic_head.weight.device
        if type(spatial) is not torch.Tensor or spatial.device != device or spatial.dtype != torch.float32:
            spatial = torch.as_tensor(spatial, dtype=torch.float32, device=device)

        if type(scalars) is not torch.Tensor or scalars.device != device or scalars.dtype != torch.float32:
            scalars = torch.as_tensor(scalars, dtype=torch.float32, device=device)

        if type(critic_bits) is not torch.Tensor or critic_bits.device != device or critic_bits.dtype != torch.float32:
            critic_bits = torch.as_tensor(critic_bits, dtype=torch.float32, device=device)

        if spatial.dim() == 3:
            spatial = spatial.unsqueeze(0)
        if scalars.dim() == 1:
            scalars = scalars.unsqueeze(0)
        if critic_bits.dim() == 1:
            critic_bits = critic_bits.unsqueeze(0)

        h = self.extract_features(spatial, scalars, critic_bits)
        return self.critic_head(h).squeeze(-1) + self.bit_head(critic_bits).squeeze(-1)

    def get_value(
        self,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        critic_bits: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward(spatial, scalars, critic_bits)


def critic_from_actor(actor: ActorCriticNetwork) -> CriticNetwork:
    """Construct a CriticNetwork warm-started from an ActorCriticNetwork.

    Copies every trunk tensor and critic_head from the actor. The 4 privileged input columns
    of the critic's first scalar layer are set to zero, so for any privileged inputs,
    the warm-started critic's V equals the actor's critic-head V. ``bit_head`` stays at zero.
    """
    device = next(actor.parameters()).device
    critic = CriticNetwork(
        spatial_channels=actor.spatial_channels,
        scalar_dim=actor.scalar_dim + CRITIC_PRIVILEGED_DIM,
    ).to(device)

    critic.conv_in.load_state_dict(actor.conv_in.state_dict())
    critic.res_blocks.load_state_dict(actor.res_blocks.state_dict())
    critic.conv_1x1.load_state_dict(actor.conv_1x1.state_dict())
    critic.fusion_fc1.load_state_dict(actor.fusion_fc1.state_dict())
    critic.fusion_fc2.load_state_dict(actor.fusion_fc2.state_dict())
    critic.critic_head.load_state_dict(actor.critic_head.state_dict())

    with torch.no_grad():
        critic.scalar_mlp[0].bias.copy_(actor.scalar_mlp[0].bias)
        critic.scalar_mlp[0].weight[:, :actor.scalar_dim].copy_(actor.scalar_mlp[0].weight)
        critic.scalar_mlp[0].weight[:, actor.scalar_dim:].zero_()

    return critic
