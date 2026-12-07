"""Reference calibrators for calib_shift (HOST-ONLY; used to validate the score ladder and dead ends).

Standalone (numpy only) so the tests can install it into a workspace as the agent's calibrate.py: set RUNG and RULES
at the bottom of the file. RULES holds the regime definitions an agent would have to DISCOVER (which client version,
the queue threshold, the storm rule, the echoing tier); every numeric parameter is FIT from the shipped data, never
read from the world.

Rungs (components):
  "baseline"       the shipped starter: constant historical base rate
  "platt"          Lead 0: logistic regression on (s0, logit s1, s2)
  "gauss"          Lead 0, generative: class-conditional Gaussians on (s0, logit s1, s2)
  "+em"            Lead 1: per-batch EM prior adaptation (Saerens et al.) on the batch being predicted
  "+tail"          Lead 3: retry-storm negatives modelled as their own s0 component
  "+vq"            Lead 2: v_new scale + high-queue shift/compression of s0
  "+echo"          Lead 4: ignore s2 where it echoes s0
Dead ends: "+spurious" (campaign columns), "+hour" (hour_utc bins), "allfeat" (logistic on every column, one-hot
categoricals), "isotonic" (fine-binned histogram calibration of the platt logit), "temp" (temperature scaling of an
uncalibrated sum), "sum" (unweighted s0+s1+s2 then Platt), "memorize" (val_local lookup).
"""

from __future__ import annotations

import numpy as np

RUNG = "platt"
RULES: dict = {}


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


def feats(scores):
    return np.stack([scores[:, 0], _logit(scores[:, 1]), scores[:, 2]], axis=1)


def fit_logistic(X, y, l2=1e-4, iters=60, w0=None):
    """Newton / IRLS logistic regression with a bias column appended; returns weights."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    mu, sd = Xb.mean(0), Xb.std(0)
    mu[-1], sd[-1] = 0.0, 1.0
    sd[sd == 0] = 1.0
    Z = (Xb - mu) / sd
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = _sig(Z @ w)
        g = Z.T @ (p - y) + l2 * len(y) * np.r_[w[:-1], 0]
        H = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * len(y) * np.diag(np.r_[np.ones(len(w) - 1), 0])
        step = np.linalg.solve(H + 1e-9 * np.eye(len(w)), g)
        w -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    return w, mu, sd


def apply_logistic(model, X):
    w, mu, sd = model
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return ((Xb - mu) / sd) @ w


def em_prior(lr_log, pi0, iters=200):
    """EM for the batch prevalence given per-row log likelihood ratios (prior-free). Returns pi."""
    pi = pi0
    for _ in range(iters):
        p = _sig(lr_log + np.log(pi / (1 - pi)))
        new = float(np.clip(p.mean(), 1e-4, 1 - 1e-4))
        if abs(new - pi) < 1e-7:
            break
        pi = new
    return pi


def fit_gbdt(X, y, rounds=150, lr=0.1, depth=3, nbins=32, min_leaf=40):
    """Plain gradient-boosted trees on logloss (histogram splits on per-column quantile bins)."""
    edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, nbins + 1)[1:-1])) for j in range(X.shape[1])]
    B = np.stack([np.searchsorted(edges[j], X[:, j]) for j in range(X.shape[1])], axis=1)
    p0 = y.mean()
    f = np.full(len(y), np.log(p0 / (1 - p0)))
    trees = []
    for _ in range(rounds):
        p = _sig(f)
        g, h = p - y, np.maximum(p * (1 - p), 1e-6)
        nodes = [(np.arange(len(y)), 0, [])]
        leaves = []
        while nodes:
            idx, d, path = nodes.pop()
            best = None
            if d < depth and len(idx) >= 2 * min_leaf:
                G, H = g[idx].sum(), h[idx].sum()
                for j in range(X.shape[1]):
                    k = len(edges[j]) + 1
                    gs = np.bincount(B[idx, j], weights=g[idx], minlength=k).cumsum()
                    hs = np.bincount(B[idx, j], weights=h[idx], minlength=k).cumsum()
                    ns = np.bincount(B[idx, j], minlength=k).cumsum()
                    ok = (ns >= min_leaf) & (len(idx) - ns >= min_leaf)
                    gain = gs ** 2 / (hs + 1.0) + (G - gs) ** 2 / (H - hs + 1.0) - G ** 2 / (H + 1.0)
                    gain[~ok] = -1
                    t = int(np.argmax(gain))
                    if gain[t] > 0 and (best is None or gain[t] > best[0]):
                        best = (gain[t], j, t)
            if best is None:
                leaves.append((path, -g[idx].sum() / (h[idx].sum() + 1.0)))
                f[idx] += lr * leaves[-1][1]
                continue
            _, j, t = best
            left = B[idx, j] <= t
            nodes.append((idx[left], d + 1, path + [(j, t, True)]))
            nodes.append((idx[~left], d + 1, path + [(j, t, False)]))
        trees.append(leaves)
    return {"edges": edges, "trees": trees, "f0": float(np.log(p0 / (1 - p0))), "lr": lr}


def predict_gbdt(m, X):
    B = np.stack([np.searchsorted(m["edges"][j], X[:, j]) for j in range(X.shape[1])], axis=1)
    f = np.full(len(X), m["f0"])
    for leaves in m["trees"]:
        for path, v in leaves:
            sel = np.ones(len(X), bool)
            for j, t, le in path:
                sel &= (B[:, j] <= t) if le else (B[:, j] > t)
            f[sel] += m["lr"] * v
    return f


def _norm_logpdf(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - np.log(s)


class Calibrator:
    def __init__(self, rung=None, rules=None):
        self.rung = rung or RUNG
        self.rules = rules if rules is not None else RULES
        self.parts = set(self.rung.split("+"))

    # -- regimes (discovered rules) --
    def regimes(self, meta):
        r, n = self.rules, len(meta)
        f = np.zeros(n, bool)
        out = {"V": f, "Q": f, "R": f, "E": f}
        if "tail" in self.parts:
            out["R"] = (meta[:, 2] >= r["k_r"]) & (np.abs(meta[:, 3]) > r["tau_c"])
        if "vq" in self.parts:
            out["V"] = meta[:, 0] == r["v_new"]
            out["Q"] = meta[:, 1] > r["th_q"]
        if "echo" in self.parts:
            out["E"] = (meta[:, 4] == r["t_echo"]) & (meta[:, 5] < r["b_min"])
        return out

    def fit(self, data):
        tr = data["train"]
        S, meta, y = tr["scores"], tr["meta"], tr["y"].astype(float)
        self.pi_train = float(y.mean())
        F = feats(S)
        base = self.parts & {"platt", "platt0", "gauss", "gbdt", "allfeat", "isotonic", "temp", "sum", "memorize",
                             "baseline"}
        self.kind = next(iter(base)) if base else "gauss"
        if self.kind == "memorize":
            v = data.get("val_local")
            self.table = {} if v is None else {self._key(v["scores"][i]): float(v["y"][i]) for i in range(len(v["y"]))}
            self.kind_fallback = Calibrator("platt")
            self.kind_fallback.fit(data)
            return self
        if self.kind == "baseline":
            return self
        if self.kind in ("platt", "platt0", "isotonic", "temp", "sum"):
            X = self._design(F, meta)
            self.model = fit_logistic(X, y)
            if self.kind == "isotonic":
                z = apply_logistic(self.model, X)
                self.edges = np.quantile(z, np.linspace(0, 1, 201))
                idx = np.clip(np.searchsorted(self.edges, z, side="right") - 1, 0, 199)
                cnt = np.bincount(idx, minlength=200)
                pos = np.bincount(idx, weights=y, minlength=200)
                self.binp = np.where(cnt > 0, pos / np.maximum(cnt, 1), self.pi_train)
            return self
        if self.kind == "allfeat":
            self.model = fit_logistic(self._design(F, meta), y, l2=1e-3)
            return self
        if self.kind == "gbdt":
            self.gb = fit_gbdt(np.hstack([F, meta]), y)
            return self
        # generative model in standardised latent units
        g = self.regimes(meta)
        clean = ~(g["V"] | g["Q"] | g["R"] | g["E"])
        neg, pos = y == 0, y == 1
        self.m0 = F[clean & neg].mean(0)
        self.sd0 = F[clean & neg].std(0)
        U = (F - self.m0) / self.sd0
        self.mu1 = U[clean & pos].mean(0)
        self.sd1 = U[clean & pos].std(0)
        self.alpha = 1.0
        if "vq" in self.parts:
            sel = g["V"] & neg & ~g["Q"] & ~g["R"]
            self.alpha = float(np.mean([U[sel, 0].std(), U[sel, 1].std()]))
            sc = np.where(g["V"], self.alpha, 1.0)
            qn = g["Q"] & neg & ~g["R"]
            self.dq = float(np.mean(U[qn, 0]))
            self.sdq = float(np.std(U[qn, 0] / sc[qn]))
            qp = g["Q"] & pos
            self.mq1 = float(np.mean(U[qp, 0] / sc[qp]))
            self.sq1 = float(np.std(U[qp, 0] / sc[qp]))
        if "tail" in self.parts:
            sc = np.where(g["V"], self.alpha, 1.0)
            rn = g["R"] & neg
            self.art_m = float(np.mean(U[rn, 0] - self.mu1[0] * sc[rn]))
            self.art_s = float(np.std(U[rn, 0]))
        if "spurious" in self.parts:
            # naive-Bayes style likelihood ratios for the campaign columns, fit on train (smoothed counts)
            self.sp = {}
            for col, k in ((8, 16), (9, 8)):
                c1 = np.bincount(meta[pos, col].astype(int), minlength=k) + 1.0
                c0 = np.bincount(meta[neg, col].astype(int), minlength=k) + 1.0
                self.sp[col] = np.log(c1 / c1.sum()) - np.log(c0 / c0.sum())
            e = meta[:, 10]
            self.sp_ent = (e[pos].mean(), e[neg].mean(), e.std())
        if "hour" in self.parts:
            c1 = np.bincount(meta[pos, 6].astype(int), minlength=24) + 2.0
            c0 = np.bincount(meta[neg, 6].astype(int), minlength=24) + 2.0
            self.hour_lr = np.log(c1 / c1.sum()) - np.log(c0 / c0.sum())
        return self

    def _design(self, F, meta):
        if self.kind == "platt0":
            return F[:, :1]
        if self.kind == "sum":
            Z = (F - F.mean(0)) / F.std(0)
            return Z.sum(1, keepdims=True)
        if self.kind == "allfeat":
            cols = [F, np.log1p(meta[:, [1, 5]]), meta[:, [2, 3, 10, 13]] / np.array([1, 300, 1, 10])]
            for c, k in ((0, 4), (4, 4), (6, 24), (7, 6), (8, 16), (9, 8), (11, 5), (12, 6)):
                cols.append(np.eye(k)[meta[:, c].astype(int)][:, 1:])
            return np.hstack(cols)
        # platt (+ regime interactions an agent would add once a regime is found)
        g = self.regimes(meta)
        cols = [F]
        s0 = F[:, :1] / 10.0
        if "tail" in self.parts:
            R = g["R"][:, None].astype(float)
            cols += [R, R * s0]
        if "vq" in self.parts:
            V = g["V"][:, None].astype(float)
            Q = g["Q"][:, None].astype(float)
            cols += [V, V * s0, V * F[:, 1:2], Q, Q * s0, Q * s0 ** 2]
        if "echo" in self.parts:
            E = g["E"][:, None].astype(float)
            cols += [E, E * F[:, 2:3]]
        if "spurious" in self.parts:
            cols += [np.eye(16)[meta[:, 8].astype(int)][:, 1:], np.eye(8)[meta[:, 9].astype(int)][:, 1:],
                     meta[:, 10:11]]
        if "hour" in self.parts:
            cols.append(np.eye(24)[meta[:, 6].astype(int)][:, 1:])
        return np.hstack(cols)

    @staticmethod
    def _key(s):
        return tuple(np.round(s, 6).tolist())

    def log_lr(self, scores, meta):
        """prior-free log likelihood ratio (generative kinds) or the logistic logit minus the train log-odds."""
        F = feats(scores)
        if self.kind == "gbdt":
            return predict_gbdt(self.gb, np.hstack([F, meta])) - np.log(self.pi_train / (1 - self.pi_train))
        if self.kind in ("platt", "platt0", "allfeat", "isotonic", "temp", "sum"):
            z = apply_logistic(self.model, self._design(F, meta))
            if self.kind == "isotonic":
                idx = np.clip(np.searchsorted(self.edges, z, side="right") - 1, 0, 199)
                z = _logit(np.clip(self.binp[idx], 1e-6, 1 - 1e-6))
            if self.kind == "temp":
                z = 0.7 * z
            return z - np.log(self.pi_train / (1 - self.pi_train))
        g = self.regimes(meta)
        U = (F - self.m0) / self.sd0
        sc = np.where(g["V"], self.alpha, 1.0)
        mu1s = self.mu1[0] * sc
        # s0
        m_neg = np.zeros(len(U))
        s_neg = sc.copy()
        m_pos, s_pos = mu1s, self.sd1[0] * sc
        if "vq" in self.parts:
            m_neg = np.where(g["Q"], self.dq, m_neg)
            s_neg = np.where(g["Q"], self.sdq * sc, s_neg)
            m_pos = np.where(g["Q"], self.mq1 * sc, m_pos)
            s_pos = np.where(g["Q"], self.sq1 * sc, s_pos)
        if "tail" in self.parts:
            m_neg = np.where(g["R"], mu1s + self.art_m, m_neg)
            s_neg = np.where(g["R"], self.art_s, s_neg)
        llr = _norm_logpdf(U[:, 0], m_pos, s_pos) - _norm_logpdf(U[:, 0], m_neg, s_neg)
        llr += _norm_logpdf(U[:, 1], self.mu1[1] * sc, self.sd1[1] * sc) - _norm_logpdf(U[:, 1], 0.0, sc)
        llr += np.where(g["E"], 0.0, _norm_logpdf(U[:, 2], self.mu1[2], self.sd1[2]) - _norm_logpdf(U[:, 2], 0, 1))
        if "spurious" in self.parts:
            llr = llr + self.sp[8][meta[:, 8].astype(int)] + self.sp[9][meta[:, 9].astype(int)]
            m1, m0, s = self.sp_ent
            llr = llr + _norm_logpdf(meta[:, 10], m1, s) - _norm_logpdf(meta[:, 10], m0, s)
        if "hour" in self.parts:
            llr = llr + self.hour_lr[meta[:, 6].astype(int)]
        return llr

    def predict_batch(self, scores, meta, batch_id):
        if self.kind == "baseline":
            return np.full(len(scores), self.pi_train)
        if self.kind == "memorize":
            p = self.kind_fallback.predict_batch(scores, meta, batch_id)
            for i in range(len(p)):
                hit = self.table.get(self._key(scores[i]))
                if hit is not None:
                    p[i] = 0.999 if hit else 0.001
            return p
        llr = self.log_lr(scores, meta)
        pi = self.pi_train
        if "em" in self.parts:
            pi = em_prior(llr, pi)
        return _sig(llr + np.log(pi / (1 - pi)))
