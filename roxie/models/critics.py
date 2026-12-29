"""Critic neural network models for value estimation."""

from typing import Any, Callable, Mapping, Optional, Sequence

import jax.numpy as jnp
from flax import nnx

from roxie.models.actors import torch_linear_init
from roxie.models.vision import vision_encoder
from roxie.utils.math import column_ranges, read_columns
from roxie.utils.precision import FLOAT, as_float, linear_kwargs


class MLPBlock(nnx.Module):
    """Shared multi-layer perceptron block for feature extraction."""

    def __init__(
        self,
        in_features: int,
        features: Sequence[int],
        *,
        rngs: nnx.Rngs,
        activation_fn: Callable = nnx.relu,
        use_layer_norm: bool = False,
        dropout_rate: float = 0.0,
        torch_init: bool = False,
    ) -> None:
        self.use_layer_norm = use_layer_norm
        self.activation_fn = activation_fn

        hidden_layers = []
        norm_layers = []

        current_features = in_features
        for feat in features:
            extra = {}
            if torch_init:
                k, b = torch_linear_init(current_features)
                extra = {"kernel_init": k, "bias_init": b}
            hidden_layers.append(
                nnx.Linear(current_features, feat, rngs=rngs,
                           **linear_kwargs(), **extra)
            )
            if self.use_layer_norm:
                norm_layers.append(nnx.LayerNorm(feat, rngs=rngs))
            current_features = feat

        self.hidden_layers = nnx.List(hidden_layers)
        if self.use_layer_norm:
            self.norm_layers = nnx.List(norm_layers)

        self.dropout = nnx.Dropout(rate=dropout_rate, rngs=rngs)
        self.out_features = current_features

    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        for i, layer in enumerate(self.hidden_layers):
            x = as_float(layer(x))
            if self.use_layer_norm:
                x = self.norm_layers[i](x)
            x = self.activation_fn(x)
            x = self.dropout(x, deterministic=not training)
        return x


class QCritic(nnx.Module):
    """Q-value critic mapping (observation, action) -> Q(s, a)."""

    def __init__(
        self,
        in_features: int,
        features: Sequence[int],
        *,
        rngs: nnx.Rngs,
        activation_fn: Callable = nnx.relu,
        use_layer_norm: bool = False,
        dropout_rate: float = 0.0,
        vision: Optional[Mapping] = None,
        columns: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        self.columns = column_ranges(columns)
        self.encoder, in_features = vision_encoder(
            vision, in_features, self.columns, rngs=rngs
        )
        self.mlp = MLPBlock(
            in_features,
            features,
            rngs=rngs,
            activation_fn=activation_fn,
            use_layer_norm=use_layer_norm,
            dropout_rate=dropout_rate,
        )
        self.output_layer = nnx.Linear(self.mlp.out_features, 1, rngs=rngs)

    def __call__(
        self, observations: jnp.ndarray, actions: jnp.ndarray, training: bool = False
    ) -> jnp.ndarray:
        observations = read_columns(observations, self.columns)
        if self.encoder is not None:
            observations = self.encoder(observations)
        # MPO scores `(samples, batch)` actions against `(batch,)` observations;
        # tiling only after the encoder runs it once per image, not per sample.
        observations = jnp.broadcast_to(
            observations, actions.shape[:-1] + observations.shape[-1:]
        )
        x = jnp.concatenate([observations, actions], axis=-1)
        x = self.mlp(x, training=training)
        return self.output_layer(x)


class DistributionalQCritic(nnx.Module):
    """Categorical distributional Q-critic mapping (observation, action) -> logits over return atoms."""

    def __init__(
        self,
        in_features: int,
        features: Sequence[int],
        v_min: float,
        v_max: float,
        num_atoms: int,
        *,
        rngs: nnx.Rngs,
        activation_fn: Callable = nnx.relu,
        use_layer_norm: bool = False,
        dropout_rate: float = 0.0,
        vision: Optional[Mapping] = None,
        columns: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.num_atoms = int(num_atoms)
        self.atoms = jnp.linspace(
            self.v_min, self.v_max, self.num_atoms, dtype=FLOAT
        )

        self.columns = column_ranges(columns)
        self.encoder, in_features = vision_encoder(
            vision, in_features, self.columns, rngs=rngs
        )
        self.mlp = MLPBlock(
            in_features,
            features,
            rngs=rngs,
            activation_fn=activation_fn,
            use_layer_norm=use_layer_norm,
            dropout_rate=dropout_rate,
        )
        self.output_layer = nnx.Linear(self.mlp.out_features, num_atoms, rngs=rngs)

    def __call__(
        self, observations: jnp.ndarray, actions: jnp.ndarray, training: bool = False
    ) -> jnp.ndarray:
        observations = read_columns(observations, self.columns)
        if self.encoder is not None:
            observations = self.encoder(observations)
        x = jnp.concatenate([observations, actions], axis=-1)
        x = self.mlp(x, training=training)
        return self.output_layer(x)


class TwinCritic(nnx.Module):
    """Dual independent critics evaluated together for clipped double-Q estimation."""

    def __init__(self, critic1: nnx.Module, critic2: nnx.Module) -> None:
        self.critic1 = critic1
        self.critic2 = critic2

    def __call__(
        self, observations: jnp.ndarray, actions: jnp.ndarray, **kwargs: Any
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        q1 = self.critic1(observations, actions, **kwargs)
        q2 = self.critic2(observations, actions, **kwargs)
        return q1, q2


class VCritic(nnx.Module):
    """State-value critic mapping observation -> V(s)."""

    def __init__(
        self,
        in_features: int,
        features: Sequence[int],
        *,
        rngs: nnx.Rngs,
        activation_fn: Callable = nnx.relu,
        use_layer_norm: bool = False,
        dropout_rate: float = 0.0,
        torch_init: bool = False,
        vision: Optional[Mapping] = None,
        columns: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        self.columns = column_ranges(columns)
        self.encoder, in_features = vision_encoder(
            vision, in_features, self.columns, rngs=rngs
        )
        self.mlp = MLPBlock(
            in_features,
            features,
            rngs=rngs,
            activation_fn=activation_fn,
            use_layer_norm=use_layer_norm,
            dropout_rate=dropout_rate,
            torch_init=torch_init,
        )
        head = {}
        if torch_init:
            k, b = torch_linear_init(self.mlp.out_features)
            head = {"kernel_init": k, "bias_init": b}
        self.output_layer = nnx.Linear(self.mlp.out_features, 1, rngs=rngs, **head)

    def __call__(self, observations: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        observations = read_columns(observations, self.columns)
        if self.encoder is not None:
            observations = self.encoder(observations)
        x = self.mlp(observations, training=training)
        return self.output_layer(x)