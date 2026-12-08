"""Constrained, model-based process-parameter recommendation.

Score(x) = P(Target|x) - alpha * P(Waste|x) - beta * mean_j(|x_j - x0_j| / range_j)

Feasibility (a candidate is rejected unless ALL hold):
  1. every parameter lies inside the observed training range (or a narrower user range);
  2. non-controllable parameters keep their current value;
  3. the candidate is close to real training data: its nearest-neighbour distance (standardised
     space) is <= the 95th percentile of nearest-neighbour distances among training samples.
     This keeps the search inside the region the model has actually seen.

Recommendations are MODEL-PREDICTED hypotheses, not causal guarantees; they need physical
validation on the machine before use.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .config import RANDOM_STATE, TARGET_IDX, WASTE_IDX


@dataclass
class Recommendation:
    current: pd.Series
    recommended: pd.Series
    current_proba: np.ndarray
    recommended_proba: np.ndarray
    current_score: float
    recommended_score: float
    improved: bool
    n_candidates: int
    n_feasible: int
    table: pd.DataFrame = field(repr=False)


class ProcessRecommender:
    def __init__(self, model, X_train: pd.DataFrame, controllable: list[str],
                 alpha: float = 1.0, beta: float = 0.2, nn_quantile: float = 0.95,
                 bounds: dict | None = None):
        self.model = model
        self.cols = list(X_train.columns)
        self.controllable = [c for c in controllable if c in self.cols]
        self.alpha, self.beta = alpha, beta
        self.lo = X_train.min()
        self.hi = X_train.max()
        if bounds:                                   # optional narrower engineering limits
            for c, (lo, hi) in bounds.items():
                self.lo[c] = max(self.lo[c], lo); self.hi[c] = min(self.hi[c], hi)
        self.range = (self.hi - self.lo).replace(0, 1.0)
        # data-support check in standardised space
        self.mu, self.sd = X_train.mean(), X_train.std().replace(0, 1.0)
        Z = ((X_train - self.mu) / self.sd).values
        self.nn = NearestNeighbors(n_neighbors=2).fit(Z)
        d, _ = self.nn.kneighbors(Z)
        self.nn_threshold = float(np.quantile(d[:, 1], nn_quantile))

    # -------------------------------------------------------------- scoring
    def _proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.cols])

    def score(self, X: pd.DataFrame, x0: pd.Series, proba=None) -> np.ndarray:
        p = self._proba(X) if proba is None else proba
        change = (X[self.controllable] - x0[self.controllable]).abs() / self.range[self.controllable]
        return p[:, TARGET_IDX] - self.alpha * p[:, WASTE_IDX] - self.beta * change.mean(axis=1).values

    def feasible(self, X: pd.DataFrame) -> np.ndarray:
        in_range = ((X >= self.lo - 1e-9) & (X <= self.hi + 1e-9)).all(axis=1).values
        d, _ = self.nn.kneighbors(((X - self.mu) / self.sd).values, n_neighbors=1)
        return in_range & (d[:, 0] <= self.nn_threshold)

    # -------------------------------------------------------------- search
    def _candidates(self, x0: pd.Series, rng, n_global: int, n_local: int, centre=None, sigma=0.10):
        k = len(self.controllable)
        lo, hi = self.lo[self.controllable].values, self.hi[self.controllable].values
        rows = []
        if n_global:
            rows.append(rng.uniform(lo, hi, size=(n_global, k)))
        c = (x0 if centre is None else centre)[self.controllable].values
        if n_local:
            rows.append(np.clip(c + rng.normal(0, sigma, (n_local, k)) * (hi - lo), lo, hi))
        cand = np.repeat(x0.values[None, :], sum(len(r) for r in rows), axis=0)
        cand = pd.DataFrame(cand, columns=self.cols)
        cand[self.controllable] = np.vstack(rows)
        return cand

    def recommend(self, x0: pd.Series, n_global: int = 1500, n_local: int = 1500,
                  refine_rounds: int = 2, seed: int = RANDOM_STATE) -> Recommendation:
        x0 = x0[self.cols].astype(float)
        rng = np.random.default_rng(seed)
        X0 = x0.to_frame().T
        p0 = self._proba(X0)[0]
        s0 = float(self.score(X0, x0, p0[None, :])[0])

        cand = self._candidates(x0, rng, n_global, n_local)
        # also consider real training-like settings from nearby observed processes
        pool = [cand]
        best_X, best_s, best_p = None, -np.inf, None
        n_total = n_feas = 0
        for r in range(refine_rounds + 1):
            C = pd.concat(pool, ignore_index=True)
            ok = self.feasible(C)
            n_total += len(C); n_feas += int(ok.sum())
            if ok.any():
                F = C[ok].reset_index(drop=True)
                P = self._proba(F)
                S = self.score(F, x0, P)
                i = int(np.argmax(S))
                if S[i] > best_s:
                    best_s, best_X, best_p = float(S[i]), F.iloc[i], P[i]
            if best_X is None or r == refine_rounds:
                break
            # local refinement around the incumbent with a shrinking radius
            pool = [self._candidates(x0, rng, 0, 800, centre=best_X, sigma=0.04 / (r + 1))]

        improved = best_X is not None and best_s > s0 + 1e-6
        rec = best_X if improved else x0
        prec = best_p if improved else p0
        table = pd.DataFrame({"Current": x0, "Recommended": rec,
                              "Change": rec - x0,
                              "Change %": np.where(x0 != 0, (rec - x0) / x0.abs() * 100, 0.0),
                              "Controllable": [c in self.controllable for c in self.cols]})
        return Recommendation(x0, rec, p0, prec, s0, best_s if improved else s0, improved,
                              n_total, n_feas, table)
