"""Polynomial terminal payoffs for the same chain SOS and tensor-control LP."""

from fractions import Fraction as F
import numpy as np
from .sdp_builder import ChainSDP
from .revision_models import ChainBernsteinLP
from .polynomial import add, mul, scale


def payoff(kind, x, s, t):
    b = F(3, 20)
    if isinstance(s, np.ndarray):
        b = float(b)
    if kind == "huber":
        if isinstance(s, np.ndarray):
            return np.where(abs(s) <= b, s * s / (2 * b), abs(s) - b / 2)
        return s * s / (2 * b) if abs(s) <= b else abs(s) - b / 2
    if kind == "quartic":
        return (s * s - (0.1225 if isinstance(s, np.ndarray) else F(49, 400))) ** 2
    if kind == "inverted":
        return -(s**4) + s * s / 2
    if kind == "cubic":
        return (t * s - x) * x * x / (t - 1)
    if kind in ("band", "butterfly"):
        b = (
            (0.25 if isinstance(s, np.ndarray) else F(1, 4))
            if kind == "butterfly"
            else b
        )
        return (
            np.maximum(b - abs(s), 0)
            if isinstance(s, np.ndarray)
            else max(b - abs(s), 0)
        )
    return abs(s)


class PolynomialTerminal:
    def __init__(self, *args, terminal, **kwargs):
        if kwargs.get("dense") or kwargs.get("basis", "chebyshev") != "chebyshev":
            raise ValueError(
                "polynomial terminal blocks require a Chebyshev chain model"
            )
        kwargs["payoff"] = "butterfly" if terminal == "butterfly" else "straddle"
        self.terminal = terminal
        super().__init__(*args, **kwargs)
        self.payoff = terminal

    def terminal_value(self, x, s):
        return payoff(self.terminal, x, s, self.T)

    def terminal_branches(self, branches):
        b = F(3, 20)
        bounds = {
            "huber": [-1, -b, b, 1],
            "band": [-1, -b, 0, b, 1],
            "quartic": [-1, 1],
            "inverted": [-1, 1],
            "cubic": [-1, 1],
        }
        if self.terminal == "straddle" or self.terminal == "butterfly":
            return branches
        return {
            f"piece{i}": (F(lo), F(hi), 0, 0)
            for i, (lo, hi) in enumerate(
                zip(bounds[self.terminal], bounds[self.terminal][1:])
            )
        }

    def terminal_cost(self, kind, x, s, unit):
        b = F(3, 20)
        sq = mul(s, s)
        if self.terminal == "huber":
            return {
                "piece0": add(scale(s, -1), unit, -b / 2),
                "piece1": scale(sq, 1 / (2 * b)),
                "piece2": add(s, unit, -b / 2),
            }[kind]
        if self.terminal == "quartic":
            v = add(sq, unit, -F(49, 400))
            return mul(v, v)
        if self.terminal == "inverted":
            return add(scale(sq, F(1, 2)), mul(sq, sq), -1)
        if self.terminal == "cubic":
            return scale(mul(add(scale(s, self.T), x, -1), mul(x, x)), F(1, self.T - 1))
        if self.terminal == "band":
            return {
                "piece0": {},
                "piece1": add(s, unit, b),
                "piece2": add(scale(s, -1), unit, b),
                "piece3": {},
            }[kind]
        return super().terminal_cost(kind, x, s, unit)


class OralSOS(PolynomialTerminal, ChainSDP):
    pass


class OralBernstein(PolynomialTerminal, ChainBernsteinLP):
    pass
