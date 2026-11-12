"""Closed-form calibration of the critic's direct privileged-bit path.

The critic value is ``V = critic_head(h) + bit_head(bits)``. Over episode-complete learning samples that
carry at least one privileged bit, the residual ``return - V`` is regressed on the bits with a ridge
penalty; the solution is an increment for ``bit_head.weight``. Only normal-equation statistics are
accumulated, so a calibration phase costs a few matrix products per generation.
"""

from __future__ import annotations
from typing import Any
import numpy as np

NUM_BITS: int = 4
DEFAULT_RIDGE: float = 1.0


def episode_complete_mask(dones: Any) -> np.ndarray:
    """Return a boolean ``[T, S]`` mask that is True where a ``done`` occurs at the same or a later step of the slot.

    Samples outside the mask belong to an episode that is still running at the end of the buffer.
    """
    d = np.asarray(dones, dtype=bool)
    return np.logical_or.accumulate(d[::-1], axis=0)[::-1]


class BitCalibration:
    """Accumulates ridge-regression statistics of the value residual against the privileged bits."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Discard all accumulated statistics."""
        self._xtx = np.zeros((NUM_BITS, NUM_BITS), dtype=np.float64)
        self._xty = np.zeros(NUM_BITS, dtype=np.float64)
        self._sum_e2 = np.zeros(NUM_BITS, dtype=np.float64)
        self._counts = np.zeros(NUM_BITS, dtype=np.int64)

    @property
    def counts(self) -> np.ndarray:
        """Number of accumulated samples that have each bit set, shape ``[4]``."""
        return self._counts.copy()

    def add(
        self,
        returns_mc: Any,
        values: Any,
        dones: Any,
        bits: Any,
        learning_mask: Any,
    ) -> None:
        """Accumulate the statistics of one rollout buffer.

        ``returns_mc`` and ``values`` are ``[T, S]``, ``dones`` and ``learning_mask`` are ``[T, S]`` booleans,
        and ``bits`` is ``[T, S, 4]``. A sample enters when it is a learning sample, its slot has a ``done`` at
        or after it, and at least one of its bits is set; its residual is ``returns_mc - values``. Non-finite
        returns, values or bits raise ``ValueError`` and leave the statistics unchanged.
        """
        ret = np.asarray(returns_mc, dtype=np.float64)
        val = np.asarray(values, dtype=np.float64)
        x_all = np.asarray(bits, dtype=np.float64)
        if not (np.isfinite(ret).all() and np.isfinite(val).all() and np.isfinite(x_all).all()):
            raise ValueError("calibration inputs must be finite")

        any_bit = x_all.any(axis=-1)
        selected = np.asarray(learning_mask, dtype=bool) & episode_complete_mask(dones) & any_bit
        if not selected.any():
            return

        x = x_all[selected]
        e = (ret - val)[selected]
        self._xtx += x.T @ x
        self._xty += x.T @ e
        self._sum_e2 += x.T @ (e * e)
        self._counts += x.sum(axis=0).astype(np.int64)

    def increment(self, ridge: float = DEFAULT_RIDGE) -> np.ndarray:
        """Return ``(A + ridge * I)^-1 y`` as a ``[4]`` array, or zeros when no sample was accumulated."""
        if not self._counts.any():
            return np.zeros(NUM_BITS, dtype=np.float64)
        return np.linalg.solve(self._xtx + ridge * np.eye(NUM_BITS), self._xty)

    def residual_std(self) -> np.ndarray:
        """Standard deviation of the accumulated residual among samples with each bit set; 0 for an unseen bit."""
        n = np.maximum(self._counts, 1)
        mean = self._xty / n
        var = np.maximum(self._sum_e2 / n - mean * mean, 0.0)
        return np.where(self._counts > 0, np.sqrt(var), 0.0)
