"""
Generates every figure of the manual "Good practices for neural network modeling" from synthetic,
reproducible data, and stores the numbers quoted in the captions in img/stats.json.

Usage:  python experiments.py      # trains the Keras star models once (cached in ./cache/, ~15-25 min CPU)
        python generate_plots.py   # -> img/*.png and img/stats.json (a few minutes)
Requires: numpy, pandas, matplotlib, scikit-learn, keras 3 (TensorFlow backend)
"""
import json
import os
import warnings
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import numpy as np
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import experiments as E

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "img")
os.makedirs(OUT, exist_ok=True)
S = {}  # numbers quoted in the text

# ---------- style (same palette as the modeling manual) ----------
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, ORANGE, GREEN, GOLD, PINK, DGREEN, VIOLET, RED = C
INK, INK2, GRID = "#1d1d1b", "#52514e", "#e6e5e0"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#86b6ef", "#2a78d6", "#104281"])
DIV = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#9ec5f4", "#f2f1ed", "#f2b89c", "#c2551f"])
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5,
    "axes.edgecolor": "#b9b8b2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.prop_cycle": matplotlib.cycler(color=C), "lines.linewidth": 2,
    "legend.frameon": False, "legend.fontsize": 9,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("ok", name, flush=True)


def r3(x):
    return float(round(float(x), 3))


def relu(z):
    return np.maximum(z, 0)


def square(ax, lim=1):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


# =====================================================================
# 04 · A ReLU unit is a fold
# =====================================================================
def fig_relu_fold():
    fig = plt.figure(figsize=(14, 4.3))
    ax = fig.add_subplot(1, 3, 1)
    z = np.linspace(-2, 2, 200)
    ax.plot(z, relu(z), color=BLUE, label="ReLU(z) = max(0, z)")
    ax.plot(z, relu(z + 0.5) - relu(z - 0.5), color=ORANGE, label="ReLU(z + ½) − ReLU(z − ½): a step")
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("z = w·x + b"); ax.set_ylabel("unit output")
    ax.set_title("Flat on one side, a ramp on the other"); ax.legend(loc="upper left")
    g = np.linspace(-1, 1, 81)
    xx, yy = np.meshgrid(g, g)
    for k, (title, zz) in enumerate([
        ("One unit: one straight crease", relu(1.0 * xx + 0.6 * yy - 0.1)),
        ("Three units added: a folded sheet",
         relu(xx + 0.6 * yy - 0.1) - 1.5 * relu(-0.4 * xx + yy - 0.2) + 0.8 * relu(-xx - 0.9 * yy - 0.3)),
    ]):
        a = fig.add_subplot(1, 3, k + 2, projection="3d")
        a.plot_surface(xx, yy, zz, cmap=SEQ, linewidth=0, antialiased=True, alpha=0.95)
        a.set_title(title); a.set_xlabel("x₁"); a.set_ylabel("x₂"); a.set_zlabel("output")
        a.view_init(28, -60)
    save(fig, "relu_fold")


# =====================================================================
# 04 · XOR: two folds in the same layer; the width-1 trap
# =====================================================================
def noisy_xor(n, seed):
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 2, (n, 2))
    X = c + rng.normal(0, 0.15, (n, 2))
    return X, (c[:, 0] ^ c[:, 1])


def fig_xor():
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    g = np.linspace(-0.4, 1.4, 300)
    xx, yy = np.meshgrid(g, g)
    out = relu(xx + yy) - 2 * relu(xx + yy - 1)
    im = ax[0].contourf(xx, yy, out, levels=np.linspace(0, 1.4, 15), cmap=SEQ, extend="both")
    ax[0].contour(xx, yy, out, levels=[0.5], colors=INK, linewidths=1.5)
    for c, ls in [(0, "--"), (1, "-")]:
        ax[0].plot(g, c - g, color=GOLD, lw=1.6, ls=ls)
    P = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); Y = np.array([0, 1, 1, 0])
    ax[0].scatter(P[:, 0], P[:, 1], c=[RED if t else "white" for t in Y], edgecolors=INK, s=90, zorder=3)
    ax[0].set_xlim(-0.4, 1.4); ax[0].set_ylim(-0.4, 1.4); ax[0].set_aspect("equal")
    ax[0].set_title("ŷ = h₁ − 2h₂ on the plane"); ax[0].set_xlabel("x₁"); ax[0].set_ylabel("x₂")
    s = np.linspace(-0.5, 2.5, 300)
    ax[1].plot(s, relu(s), color=BLUE, lw=1.4, ls="--", label="h₁ = ReLU(s)")
    ax[1].plot(s, relu(s - 1), color=ORANGE, lw=1.4, ls="--", label="h₂ = ReLU(s − 1)")
    ax[1].plot(s, relu(s) - 2 * relu(s - 1), color=INK, label="ŷ = h₁ − 2h₂")
    ax[1].scatter([0, 1, 2], [0, 1, 0], c=["white", RED, "white"], edgecolors=INK, s=80, zorder=3)
    ax[1].set_ylim(-0.6, 2.6); ax[1].set_xlabel("s = x₁ + x₂"); ax[1].set_title("Two folds make one bump")
    ax[1].legend(loc="upper left")
    # measured: width vs depth on noisy XOR
    Xtr, ytr = noisy_xor(400, 1); Xte, yte = noisy_xor(2000, 2)
    archs = [(1,), (1, 1, 1), (1, 1, 1, 1, 1), (2,), (2, 2), (8,)]
    res = {}
    for a in archs:
        accs = []
        for seed in range(20):
            m = MLPClassifier(hidden_layer_sizes=a, max_iter=3000, learning_rate_init=0.01, random_state=seed).fit(Xtr, ytr)
            accs.append(m.score(Xte, yte))
        res[a] = np.array(accs)
    labels = ["2→" + "→".join(map(str, a)) + "→1" for a in archs]
    for i, a in enumerate(archs):
        jitter = np.random.default_rng(i).uniform(-0.18, 0.18, 20)
        ax[2].scatter(np.full(20, i) + jitter, res[a], s=18, alpha=0.75, color=ORANGE if a[0] == 1 else BLUE)
        ax[2].plot([i - 0.3, i + 0.3], [np.median(res[a])] * 2, color=INK, lw=2)
    ax[2].axhline(0.75, color=INK2, ls=":", lw=1)
    ax[2].text(-0.45, 0.765, "3 of 4 clusters", ha="left", va="bottom", fontsize=8.5, color=INK2)
    ax[2].set_xticks(range(len(archs))); ax[2].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax[2].set_ylabel("test accuracy (20 seeds)"); ax[2].set_ylim(0.4, 1.03)
    ax[2].set_title("Width 1 never solves XOR, at any depth")
    save(fig, "xor_folds")
    S["xor"] = {"-".join(map(str, a)): dict(max=r3(v.max()), median=r3(np.median(v)), solved=int((v > 0.95).sum()))
                for a, v in res.items()}


# =====================================================================
# 04 · linear regions vs the bound 1 + n + C(n, 2)
# =====================================================================
def count_line_regions(n, seed, G=600):
    rng = np.random.default_rng(seed)
    g = np.linspace(-1, 1, G)
    xx, yy = np.meshgrid(g, g)
    pts = np.c_[xx.ravel(), yy.ravel()]
    a = rng.uniform(0, 2 * np.pi, n)
    Wn = np.c_[np.cos(a), np.sin(a)]
    c = rng.uniform(-0.7, 0.7, n)
    pat = (pts @ Wn.T + c) > 0
    return len(np.unique(pat, axis=0))


def fig_regions():
    ns = [1, 2, 3, 4, 5, 6, 8, 10, 16, 32]
    bound = [1 + n + comb(n, 2) for n in ns]
    rand = [np.mean([count_line_regions(n, s) for s in range(5)]) for n in ns]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax[0].plot(ns, bound, "k-", lw=1.5, label="bound 1 + n + C(n, 2)")
    ax[0].plot(ns, rand, "o-", color=BLUE, label="n random lines crossing the square (mean of 5)")
    units = [2, 3, 4, 5, 6, 8, 10, 16, 32]
    tr = {u: [E.result(dict(kind="shallow", recipe="default", units=u, seed=s))["regions"] for s in range(3)] for u in units}
    for u in units:
        ax[0].scatter([u] * 3, tr[u], color=ORANGE, s=22, zorder=3,
                      label="shallow nets trained on the star (default recipe)" if u == 2 else None)
    v2 = {u: [E.result(dict(kind="shallow", recipe="v2", units=u, seed=s))["regions"] for s in range(3)] for u in [16, 32, 48]}
    for u in v2:
        ax[0].scatter([u] * 3, v2[u], color=GREEN, marker="s", s=24, zorder=3,
                      label="shallow nets, tuned recipe" if u == 16 else None)
    deep = [E.result(dict(kind="deep", recipe="default", blocks=3, residual=True, seed=s)) for s in range(3)]
    ax[0].scatter([8 + 6 * 8] * 3, [d["regions"] for d in deep], color=VIOLET, marker="D", s=30, zorder=3,
                  label="deep net, 7 layers of 8 (56 ReLUs)")
    ax[0].set_xscale("log", base=2); ax[0].set_yscale("log")
    ax[0].set_xlabel("number of ReLU units (n)"); ax[0].set_ylabel("flat pieces inside [−1, 1]²")
    ax[0].set_title("Counted flat pieces vs the bound for one layer"); ax[0].legend(fontsize=8.3, loc="upper left")
    # region map of 6 random lines
    G = 500
    g = np.linspace(-1, 1, G)
    xx, yy = np.meshgrid(g, g)
    pts = np.c_[xx.ravel(), yy.ravel()]
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 2 * np.pi, 6); Wn = np.c_[np.cos(a), np.sin(a)]; c = rng.uniform(-0.6, 0.6, 6)
    _, ids = np.unique((pts @ Wn.T + c) > 0, axis=0, return_inverse=True)
    cols = np.random.default_rng(0).uniform(0.35, 0.95, (ids.max() + 1, 3))
    ax[1].imshow(cols[ids.reshape(G, G)], origin="lower", extent=(-1, 1, -1, 1))
    for k in range(6):
        if abs(Wn[k, 1]) > 1e-6:
            ax[1].plot(g, -(Wn[k, 0] * g + c[k]) / Wn[k, 1], color=INK, lw=1)
    square(ax[1]); ax[1].set_title(f"6 lines: {ids.max() + 1} pieces (bound 22)")
    save(fig, "regions_bound")
    S["regions"] = dict(bound={n: b for n, b in zip(ns, bound)}, random_lines={n: r3(r) for n, r in zip(ns, rand)},
                        trained_default={u: tr[u] for u in units}, tuned={u: v2[u] for u in v2},
                        deep3_res=[d["regions"] for d in deep], six_lines=int(ids.max() + 1))


# =====================================================================
# 04/08 · the hand-built pentagram: counting steps, not AND
# =====================================================================
def fig_pentagram():
    W, b, v, c = E.pentagram_weights()
    G = 400
    g = np.linspace(-1, 1, G)
    xx, yy = np.meshgrid(g, g)
    P = np.c_[xx.ravel(), yy.ravel()]
    H = relu(P @ W + b)
    steps = (H[:, 0::2] - H[:, 1::2])            # 5 steps, each in [0, 1]
    count = steps.sum(1).reshape(G, G)
    Xt, yt = E.make_star(4000, 7)
    Ht = relu(Xt @ W + b); st = Ht[:, 0::2] - Ht[:, 1::2]
    logit = (Ht @ v).ravel() + c[0]
    def iou(p): return ((p & (yt > 0.5)).sum() / ((p | (yt > 0.5)).sum()))
    iou_vote = iou(logit > 0)
    iou_and = iou(st.sum(1) > 4.5)
    iou_or = iou(st.sum(1) > 0.5)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6))
    cmap = ListedColormap(["#f4f8fd", "#d6e6f8", "#a9c9f1", "#6fa4e6", "#2a78d6", "#104281"])
    im = ax[0].imshow(np.round(count), origin="lower", extent=(-1, 1, -1, 1), cmap=cmap, vmin=-0.5, vmax=5.5)
    for i in range(5):
        w = W[:, 2 * i]; bb = b[2 * i] - 0.5
        ax[0].plot(g, -(w[0] * g + bb) / w[1], color=GOLD, lw=1.3)
    square(ax[0]); ax[0].set_title("5 lines; color = how many steps are on")
    cb = fig.colorbar(im, ax=ax[0], ticks=range(6), fraction=0.046); cb.set_label("steps on (0–5)")
    ox, oy = E.star_outline()
    for k, (thr, title, val, col) in enumerate([(4.5, f"AND of all 5 (count = 5): pentagon, IoU {iou_and:.3f}", iou_and, ORANGE),
                                                 (3.5, f"Vote (count ≥ 4): star, IoU {iou_vote:.3f}", iou_vote, BLUE)]):
        a = ax[k + 1]
        a.contourf(xx, yy, (count > thr).astype(float), levels=[0.5, 1.5], colors=[col], alpha=0.55)
        a.plot(ox, oy, color=INK, lw=1.2, ls="--")
        square(a); a.set_title(title)
    save(fig, "pentagram")
    S["pentagram"] = dict(iou_vote=r3(iou_vote), iou_and=r3(iou_and), iou_or=r3(iou_or),
                          hidden_W=np.round(W, 1).tolist(), out_w=np.round(v.ravel(), 1).tolist(), out_b=float(c[0]))


# =====================================================================
# 08 · the star problem: accuracy vs IoU
# =====================================================================
def fig_star_problem():
    X, y = E.make_star(8000, 42); Xt, yt = E.make_star(4000, 7)
    S["star"] = dict(frac_inside_train=r3(y.mean()), frac_inside_test=r3(yt.mean()), always_outside_acc=r3(1 - yt.mean()))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1.3]))
    ax[0].scatter(X[:, 0], X[:, 1], c=np.where(y > 0.5, RED, "#9ec5f4"), s=1.5)
    ox, oy = E.star_outline(); ax[0].plot(ox, oy, color=INK, lw=1)
    square(ax[0]); ax[0].set_title(f"8000 training points, {y.mean():.1%} inside")
    rows = [("always “outside”", 1 - yt.mean(), 0.0)]
    picks = [("shallow 10, default", dict(kind="shallow", recipe="default", units=10, seed=1)),
             ("shallow 32, default", dict(kind="shallow", recipe="default", units=32, seed=1)),
             ("shallow 48, tuned", dict(kind="shallow", recipe="v2", units=48, seed=0)),
             ("deep 3 blocks, residual", dict(kind="deep", recipe="default", blocks=3, residual=True, seed=0))]
    for name, j in picks:
        m, res = E.load(j)
        p = m.predict(Xt, verbose=0, batch_size=4096).ravel() > 0.5
        rows.append((name, accuracy_score(yt > 0.5, p), res["iou"]))
    yy = np.arange(len(rows))
    ax[1].barh(yy + 0.2, [r[1] for r in rows], 0.38, color="#b9b8b2", label="accuracy")
    ax[1].barh(yy - 0.2, [r[2] for r in rows], 0.38, color=BLUE, label="IoU")
    for i, r in enumerate(rows):
        ax[1].text(r[1] + 0.01, i + 0.2, f"{r[1]:.3f}", va="center", fontsize=8.5, color=INK2)
        ax[1].text(r[2] + 0.01, i - 0.2, f"{r[2]:.3f}", va="center", fontsize=8.5, color=BLUE)
    ax[1].set_yticks(yy); ax[1].set_yticklabels([r[0] for r in rows]); ax[1].invert_yaxis()
    ax[1].set_xlim(0, 1.12); ax[1].legend(loc="lower right"); ax[1].set_title("Accuracy rewards doing nothing; IoU does not")
    save(fig, "star_problem")
    S["star"]["bars"] = {r[0]: dict(acc=r3(r[1]), iou=r3(r[2])) for r in rows}


# =====================================================================
# 08 · width sweep: default vs tuned recipe
# =====================================================================
def fig_width_sweep():
    units = [2, 3, 4, 5, 6, 8, 10, 16, 32]
    d = {u: [E.result(dict(kind="shallow", recipe="default", units=u, seed=s))["iou"] for s in range(3)] for u in units}
    t_units = {10: range(5), 16: range(3), 32: range(3), 48: range(3)}
    t = {u: [E.result(dict(kind="shallow", recipe="v2", units=u, seed=s))["iou"] for s in t_units[u]] for u in t_units}
    pairs = [E.result(dict(kind="pairs", recipe="v2", units=10, seed=s))["iou"] for s in range(4, 9)]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for u in units:
        ax.scatter([u] * 3, d[u], color=ORANGE, s=22, alpha=0.8)
    ax.plot(units, [np.mean(d[u]) for u in units], color=ORANGE, lw=1.4, label="default: Adam 0.01, 200 epochs, bias 0")
    for u in t:
        ax.scatter([u] * len(t[u]), t[u], color=BLUE, marker="s", s=24, alpha=0.85)
    ax.plot(list(t), [np.mean(t[u]) for u in t], color=BLUE, lw=1.4,
            label="tuned: bias ~ U(−1, 1), cosine LR from 0.02, 1000 epochs")
    ax.scatter([10.9] * 5, pairs, color=GREEN, marker="^", s=30, label="10 units, paired-crease init + tuned (5 seeds)")
    ax.axhline(S["pentagram"]["iou_vote"], color=VIOLET, ls="--", lw=1.2, label=f"hand-built 10 units, no training ({S['pentagram']['iou_vote']:.3f})")
    ax.axhline(0.90, color=RED, ls=":", lw=1.2, label="target IoU 0.90")
    ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 32, 48]); ax.set_xticklabels(["2", "4", "8", "16", "32", "48"])
    ax.set_xlabel("hidden units (one hidden layer)"); ax.set_ylabel("test IoU")
    ax.set_ylim(-0.03, 1.0); ax.legend(loc="lower right", fontsize=8.3)
    ax.set_title("One hidden layer on the star: the plateau is an optimization problem")
    save(fig, "star_width_sweep")
    S["sweep"] = dict(default={u: [r3(v) for v in d[u]] for u in units},
                      default_plateau=[r3(min(min(d[u]) for u in [6, 8, 10, 16, 32])), r3(max(max(d[u]) for u in units))],
                      tuned={u: [r3(v) for v in t[u]] for u in t}, pairs=[r3(v) for v in pairs],
                      pairs_mean=r3(np.mean(pairs)), tuned10_mean=r3(np.mean(t[10])))


# =====================================================================
# 05/08 · gallery: decision surfaces, creases and flat pieces
# =====================================================================
def plot_surface(ax, m, creases=True):
    p = m.predict(E.GRID, verbose=0, batch_size=8192).reshape(E.G, E.G)
    ax.contourf(E._xx, E._yy, p, levels=np.linspace(0, 1, 21), cmap=DIV, vmin=0, vmax=1)
    ax.contour(E._xx, E._yy, p, levels=[0.5], colors=INK, linewidths=1.6)
    ox, oy = E.star_outline(); ax.plot(ox, oy, color="white", lw=1.3, ls="--")
    if creases and "hidden" in [l.name for l in m.layers]:
        W, b = m.get_layer("hidden").get_weights()
        xs = np.linspace(-1, 1, 2)
        for k in range(W.shape[1]):
            if abs(W[1, k]) > 1e-6:
                ax.plot(xs, -(W[0, k] * xs + b[k]) / W[1, k], color=GOLD, lw=0.9)
    square(ax)


def plot_regions(ax, m):
    ids = E.region_ids(m)
    cols = np.random.default_rng(0).uniform(0.3, 0.97, (ids.max() + 1, 3))
    ax.imshow(cols[ids.reshape(E.G, E.G)], origin="lower", extent=(-1, 1, -1, 1))
    ox, oy = E.star_outline(); ax.plot(ox, oy, color=INK, lw=1.1)
    square(ax)
    return int(ids.max() + 1)


def fig_gallery():
    best32 = max(range(3), key=lambda s: E.result(dict(kind="shallow", recipe="v2", units=32, seed=s))["iou"])
    items = [("Shallow, 10 units, default", dict(kind="shallow", recipe="default", units=10, seed=1)),
             ("Shallow, 32 units, tuned", dict(kind="shallow", recipe="v2", units=32, seed=best32)),
             ("Hand-built, 10 units", None),
             ("Deep residual, 3 blocks of 8", dict(kind="deep", recipe="default", blocks=3, residual=True, seed=0))]
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.6))
    Xt, yt = E.make_star(4000, 7)
    out = {}
    for k, (name, j) in enumerate(items):
        if j is None:
            m = E.pentagram_model(); iou = E.iou(m, Xt, yt); params = m.count_params()
        else:
            m, res = E.load(j); iou = res["iou"]; params = res["params"]
        plot_surface(ax[0, k], m)
        ax[0, k].set_title(f"{name}\nIoU {iou:.3f} · {params} parameters", fontsize=10)
        n = plot_regions(ax[1, k], m)
        ax[1, k].set_title(f"{n} flat pieces", fontsize=10)
        out[name] = dict(iou=r3(iou), params=int(params), regions=n)
    save(fig, "star_gallery")
    S["gallery"] = out


# =====================================================================
# 05 · the origami view: straight-cut accuracy through the layers
# =====================================================================
def fig_origami():
    import keras
    m, _ = E.load(dict(kind="deep", recipe="default", blocks=3, residual=True, seed=0))
    X, y = E.make_star(3000, 42)
    names = ["input_dense", "block1_out", "block2_out", "block3_out"]
    t = np.linspace(-1, 1, 200)
    nl = 13
    lines = np.concatenate([np.c_[t, np.full_like(t, v)] for v in np.linspace(-1, 1, nl)] +
                           [np.c_[np.full_like(t, v), t] for v in np.linspace(-1, 1, nl)]).astype("float32")
    sub = keras.Model(m.inputs, [m.get_layer(n).output for n in names])
    hX = sub.predict(X, verbose=0); hL = sub.predict(lines, verbose=0)
    panels = [("input (x₁, x₂)", X, lines)] + list(zip(["layer 1", "block 1", "block 2", "block 3"], hX, hL))
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.9))
    scores = {}
    for a, (nm, hx, hl) in zip(ax, panels):
        if hx.shape[1] > 2:
            pca = PCA(2).fit(hx); px, pl = pca.transform(hx), pca.transform(hl)
        else:
            px, pl = hx, hl
        acc = LogisticRegression(max_iter=3000).fit(hx, y).score(hx, y)
        scores[nm] = r3(acc)
        for i in range(2 * nl):
            seg = pl[i * 200:(i + 1) * 200]
            a.plot(seg[:, 0], seg[:, 1], color="0.65", lw=0.5)
        a.scatter(px[:, 0], px[:, 1], c=np.where(y > 0.5, RED, BLUE), s=2)
        a.set_title(f"{nm}\nbest straight cut: {acc:.3f}", fontsize=10)
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    save(fig, "origami_layers")
    S["origami"] = scores


# =====================================================================
# 09 · plain vs residual deep nets
# =====================================================================
def grad_norms(blocks, residual, seed):
    import keras
    import tensorflow as tf
    m = E.build(dict(kind="deep", recipe="default", blocks=blocks, residual=residual, seed=seed))
    X, y = E.make_star(1024, 42)
    with tf.GradientTape() as tape:
        p = m(X, training=True)
        loss = keras.losses.binary_crossentropy(y[:, None], p)
        loss = tf.reduce_mean(loss)
    dense = [l for l in m.layers if isinstance(l, keras.layers.Dense)]
    grads = tape.gradient(loss, [l.kernel for l in dense])
    return [float(tf.norm(g)) for g in grads]


def fig_deep():
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4))
    X, y = E.make_star(8000, 42)
    p = y.mean(); ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    finals = {}
    for res_, col, lab in [(False, RED, "plain"), (True, GREEN, "residual")]:
        for s in range(3):
            r = E.result(dict(kind="deep", recipe="default", blocks=10, residual=res_, seed=s))
            ax[0].plot(r["loss"], color=col, lw=1.3, alpha=0.85, label=f"{lab} (3 seeds)" if s == 0 else None)
            finals[f"{lab}_s{s}"] = dict(loss=r3(r["loss"][-1]), iou=r3(r["iou"]))
    ax[0].axhline(ent, color=INK, ls="--", lw=1, label=f"entropy of the labels = {ent:.3f}")
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training loss")
    ax[0].set_title("10 blocks (21 ReLU layers of 8)"); ax[0].legend(fontsize=8.5)
    blocks = [1, 3, 6, 10]
    table = {}
    for res_, col, lab, off in [(False, RED, "plain", -0.12), (True, GREEN, "residual", 0.12)]:
        ious = [[E.result(dict(kind="deep", recipe="default", blocks=b, residual=res_, seed=s))["iou"] for s in range(3)] for b in blocks]
        for i, v in enumerate(ious):
            ax[1].scatter([i + off] * 3, v, color=col, s=22, alpha=0.85)
        ax[1].plot(np.arange(4) + off, [np.mean(v) for v in ious], color=col, lw=1.4, label=lab)
        table[lab] = {b: dict(mean=r3(np.mean(v)), min=r3(np.min(v)), values=[r3(x) for x in v]) for b, v in zip(blocks, ious)}
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels([f"{b}\n({1 + 2 * b} layers)" for b in blocks])
    ax[1].set_xlabel("residual blocks"); ax[1].set_ylabel("test IoU (3 seeds)"); ax[1].set_ylim(-0.03, 1)
    ax[1].legend(); ax[1].set_title("Depth trains only with the shortcut")
    gn = {}
    for res_, col, lab in [(False, RED, "plain"), (True, GREEN, "residual")]:
        G = np.array([grad_norms(10, res_, s) for s in range(5)])
        med = np.median(G, 0)
        ax[2].plot(np.arange(1, len(med) + 1), med, "o-", color=col, ms=3.5, lw=1.4, label=lab)
        gn[lab] = dict(first=float(f"{med[0]:.3g}"), last_hidden=float(f"{med[-2]:.3g}"), output=float(f"{med[-1]:.3g}"))
    ax[2].set_yscale("log"); ax[2].set_xlabel("Dense layer (1 = next to the input, 22 = output)")
    ax[2].set_ylabel("‖∂loss/∂W‖ at initialization"); ax[2].legend()
    ax[2].set_title("Gradient reaching each layer (median, 5 seeds)")
    save(fig, "deep_residual")
    S["deep"] = dict(entropy=r3(ent), b10=finals, table=table, grad_init=gn)


# =====================================================================
# 01 · is a network the right tool? learning curve on synthetic tabular data
# =====================================================================
def tabular(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12))
    X[:, 3] = np.exp(X[:, 3])                         # long-tailed variable
    X[:, 7] = rng.integers(0, 5, n)                   # ordinal code
    z = (1.2 * (X[:, 0] > 0.3) - 0.9 * (X[:, 1] < -0.5) + 0.8 * X[:, 2] * (X[:, 7] >= 3)
         + 0.6 * np.log(X[:, 3]) + 0.5 * X[:, 4] - 0.7 * (np.abs(X[:, 5]) > 1.2) - 0.4)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-2.0 * z))).astype(int)
    return X, y


def mlp_pipe(seed, **kw):
    pre = make_pipeline(FunctionTransformer(lambda X: np.c_[X[:, :3], np.log(X[:, 3:4]), X[:, 4:]]), StandardScaler())
    return make_pipeline(pre, MLPClassifier(hidden_layer_sizes=(64, 64), alpha=kw.get("alpha", 1e-3), early_stopping=True,
                                            max_iter=500, random_state=seed, learning_rate_init=1e-3))


def fig_tabular():
    Xte, yte = tabular(20000, 999)
    sizes = [200, 500, 1000, 3000, 10000]
    models = {
        "logistic regression": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "gradient boosting": lambda s: HistGradientBoostingClassifier(random_state=s),
        "MLP 64-64": lambda s: mlp_pipe(s),
    }
    res = {k: [] for k in models}
    for n in sizes:
        for k, f in models.items():
            aucs = []
            for s in range(5):
                X, y = tabular(n, s)
                aucs.append(roc_auc_score(yte, f(s).fit(X, y).predict_proba(Xte)[:, 1]))
            res[k].append((np.mean(aucs), np.std(aucs)))
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for (k, v), col in zip(res.items(), [INK2, ORANGE, BLUE]):
        m = np.array([a for a, _ in v]); sd = np.array([b for _, b in v])
        ax.plot(sizes, m, "o-", color=col, label=k)
        ax.fill_between(sizes, m - sd, m + sd, color=col, alpha=0.15)
    ax.set_xscale("log"); ax.set_xlabel("training rows"); ax.set_ylabel("test AUC (mean ± SD, 5 samples)")
    ax.set_title("Synthetic tabular data with thresholds and an interaction"); ax.legend()
    save(fig, "tabular_baselines")
    S["tabular"] = {k: {n: dict(mean=r3(a), sd=r3(b)) for n, (a, b) in zip(sizes, v)} for k, v in res.items()}


# =====================================================================
# 02 · scaling: same MLP, raw vs standardized inputs
# =====================================================================
def fig_scaling():
    X, y = make_classification(3000, 10, n_informative=6, random_state=4)
    scales = np.array([1, 1, 1000, 1, 0.001, 1, 50, 1, 1, 1])
    Xr = X * scales
    Xtr, Xte, ytr, yte = train_test_split(Xr, y, test_size=0.3, random_state=0, stratify=y)
    res = {"raw": [], "standardized": []}
    curves = {}
    for s in range(10):
        for k in res:
            m = MLPClassifier(hidden_layer_sizes=(32, 32), max_iter=300, random_state=s, learning_rate_init=1e-3)
            pipe = make_pipeline(StandardScaler(), m) if k == "standardized" else make_pipeline(m)
            pipe.fit(Xtr, ytr)
            res[k].append(roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1]))
            if s == 0:
                curves[k] = m.loss_curve_
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    for (k, cv), col in zip(curves.items(), [ORANGE, BLUE]):
        ax[0].plot(cv, color=col, label=k)
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training log-loss")
    ax[0].set_title("Same network, inputs on scales from 0.001 to 1000"); ax[0].legend()
    bp = ax[1].boxplot([res["raw"], res["standardized"]], widths=0.5, patch_artist=True)
    for patch, col in zip(bp["boxes"], [ORANGE, BLUE]):
        patch.set_facecolor(col); patch.set_alpha(0.35)
    ax[1].set_xticks([1, 2]); ax[1].set_xticklabels(["raw", "standardized"])
    ax[1].set_ylabel("test AUC (10 seeds)"); ax[1].set_title("Scaling changes the result, not only the speed")
    save(fig, "scaling")
    S["scaling"] = {k: dict(mean=r3(np.mean(v)), sd=r3(np.std(v)), min=r3(np.min(v))) for k, v in res.items()}
    S["scaling"]["epochs"] = {k: len(v) for k, v in curves.items()}


# =====================================================================
# 03 · leakage: target, preprocessing and temporal
# =====================================================================
def fig_leakage():
    rng = np.random.default_rng(11)
    # (a) target leakage: a class defined from PM2.5 and PM2.5 used as an input
    n = 8000
    wind = rng.gamma(2, 1.5, n); rain = rng.exponential(1, n) * (rng.uniform(size=n) < 0.3)
    hour = rng.integers(0, 24, n); rush = np.isin(hour, [7, 8, 18, 19]).astype(float)
    pm25 = np.exp(3.3 - 0.18 * wind - 0.25 * rain + 0.35 * rush + rng.normal(0, 0.45, n))
    y = (pm25 > 25).astype(int)
    base = np.c_[wind, rain, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]
    leak = np.c_[base, pm25]
    out_a = {}
    for k, Xa in [("weather + hour", base), ("… + PM2.5 itself", leak)]:
        Xtr, Xte, ytr, yte = train_test_split(Xa, y, test_size=0.3, random_state=0, stratify=y)
        m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=0)).fit(Xtr, ytr)
        out_a[k] = dict(acc=r3(m.score(Xte, yte)), auc=r3(roc_auc_score(yte, m.predict_proba(Xte)[:, 1])))
    # (b) feature selection before the split on pure noise
    Xn = rng.normal(size=(200, 2000)); yn = rng.integers(0, 2, 200)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    sel = SelectKBest(f_classif, k=20).fit(Xn, yn)
    wrong = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), sel.transform(Xn), yn, cv=cv)
    right = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), StandardScaler(), LogisticRegression(max_iter=2000)), Xn, yn, cv=cv)
    # (c) temporal: random K-fold vs forward-chaining on a slowly drifting series
    T = 1500
    level = np.cumsum(rng.normal(0, 0.3, T))
    x = level + rng.normal(0, 1, T)
    lags = 5
    Xl = np.c_[[x[i - lags:i] for i in range(lags, T)]]
    Xl = np.c_[Xl, np.arange(lags, T) / T]                     # a time index: harmless only if time is respected
    yl = x[lags:]
    mlp = lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=800, random_state=0, early_stopping=True))
    def mae_cv(splitter):
        errs = []
        for tr, te in splitter.split(Xl):
            m = mlp().fit(Xl[tr], yl[tr]); errs.append(np.mean(np.abs(m.predict(Xl[te]) - yl[te])))
        return np.mean(errs)
    mae_rand = mae_cv(KFold(5, shuffle=True, random_state=0))
    mae_time = mae_cv(TimeSeriesSplit(5))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.1))
    ks = list(out_a)
    ax[0].bar([0, 1], [out_a[k]["auc"] for k in ks], color=[BLUE, RED], width=0.55)
    for i, k in enumerate(ks):
        ax[0].text(i, out_a[k]["auc"] + 0.01, f"AUC {out_a[k]['auc']:.3f}", ha="center", fontsize=9)
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(ks); ax[0].set_ylim(0.5, 1.07)
    ax[0].set_title("Target leakage: class = [PM2.5 > 25]")
    ax[1].bar([0, 1], [wrong.mean(), right.mean()], yerr=[wrong.std(), right.std()], color=[RED, BLUE], width=0.55, capsize=4)
    ax[1].axhline(0.5, color=INK2, ls=":", lw=1)
    for i, (v, sd) in enumerate([(wrong.mean(), wrong.std()), (right.mean(), right.std())]):
        ax[1].text(i + 0.08, v + sd + 0.02, f"{v:.2f}", ha="left", fontsize=9)
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["select on all data,\nthen CV", "selection inside\neach fold"])
    ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("CV accuracy"); ax[1].set_title("Pure noise, 2000 features, 200 rows")
    ax[2].bar([0, 1], [mae_rand, mae_time], color=[RED, BLUE], width=0.55)
    for i, v in enumerate([mae_rand, mae_time]):
        ax[2].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["shuffled K-fold", "forward chaining\n(TimeSeriesSplit)"])
    ax[2].set_ylabel("CV MAE"); ax[2].set_title("Drifting series: MLP with 5 lags + time index")
    save(fig, "leakage")
    S["leakage"] = dict(target=out_a, pos_rate=r3(y.mean()), select_wrong=r3(wrong.mean()), select_right=r3(right.mean()),
                        mae_random=r3(mae_rand), mae_time=r3(mae_time))


# =====================================================================
# 07 · learning rate
# =====================================================================
def fig_lr():
    X, y = make_classification(4000, 20, n_informative=8, random_state=2, flip_y=0.03)
    X = StandardScaler().fit_transform(X)
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.25, random_state=0)
    lrs = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    out = {}
    cols = [GOLD, ORANGE, BLUE, GREEN, RED]
    for lr, col in zip(lrs, cols):
        tr_f, va_min, ep_min = [], [], []
        for s in range(3):
            m = MLPClassifier(hidden_layer_sizes=(64, 64), solver="sgd", momentum=0.9, learning_rate_init=lr,
                              random_state=s, batch_size=64)
            tr, va = [], []
            for e in range(100):
                m.partial_fit(Xtr, ytr, classes=[0, 1])
                ptr = np.clip(m.predict_proba(Xtr)[:, 1], 1e-7, 1 - 1e-7)
                pva = np.clip(m.predict_proba(Xva)[:, 1], 1e-7, 1 - 1e-7)
                tr.append(log_loss(ytr, ptr)); va.append(log_loss(yva, pva))
            tr_f.append(tr[-1]); va_min.append(min(va)); ep_min.append(int(np.argmin(va)) + 1)
            if s == 0:
                ax[0].plot(np.clip(tr, None, 10), color=col, lw=1.5, label=f"lr = {lr:g}")
        out[lr] = dict(train_final=tr_f, val_best=va_min, epoch_best=ep_min)
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training log-loss")
    ax[0].set_title("SGD with momentum 0.9, MLP 64-64, 3000 rows"); ax[0].legend(ncol=3, loc="lower left")
    ax[1].plot(lrs, [np.mean(out[l]["train_final"]) for l in lrs], "o-", color=BLUE, label="training loss after 100 epochs")
    ax[1].plot(lrs, [np.mean(out[l]["val_best"]) for l in lrs], "s-", color=ORANGE, label="best validation loss (any epoch)")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("learning rate")
    ax[1].set_ylabel("log-loss (mean of 3 seeds)"); ax[1].set_title("Too low is slow; too high does not train")
    ax[1].legend(fontsize=8.5)
    save(fig, "learning_rate")
    S["lr"] = {f"{l:g}": dict(train_final=r3(np.mean(v["train_final"])), val_best=r3(np.mean(v["val_best"])),
                              epoch_best=v["epoch_best"]) for l, v in out.items()}


# =====================================================================
# 10 · learning curves, early stopping and L2
# =====================================================================
def fig_overfit():
    X, y = make_classification(700, 30, n_informative=6, random_state=7, flip_y=0.12)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    Xtr2, Xva, ytr2, yva = train_test_split(Xtr, ytr, test_size=0.25, random_state=1, stratify=ytr)
    sc = StandardScaler().fit(Xtr2)
    A, V, T = sc.transform(Xtr2), sc.transform(Xva), sc.transform(Xte)
    def curve(alpha, seed=0, epochs=400):
        m = MLPClassifier(hidden_layer_sizes=(256, 256), alpha=alpha, learning_rate_init=1e-3, random_state=seed, batch_size=32)
        tr, va, models = [], [], []
        for e in range(epochs):
            m.partial_fit(A, ytr2, classes=[0, 1])
            tr.append(log_loss(ytr2, m.predict_proba(A))); va.append(log_loss(yva, m.predict_proba(V)))
            models.append(roc_auc_score(yte, m.predict_proba(T)[:, 1]))
        return np.array(tr), np.array(va), np.array(models)
    tr, va, te_auc = curve(1e-5)
    best = int(np.argmin(va))
    tr2, va2, te_auc2 = curve(1.0)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    ax[0].plot(tr, color=BLUE, label="training"); ax[0].plot(va, color=ORANGE, label="validation")
    ax[0].axvline(best, color=INK2, ls="--", lw=1); ax[0].text(best + 4, va.max() * 0.9, f"early stop\nepoch {best + 1}", fontsize=9)
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("log-loss")
    ax[0].set_title("MLP 256-256 on 367 rows, no regularization"); ax[0].legend()
    ax[1].plot(va, color=ORANGE, lw=1.4, label="validation, α = 1e-5")
    ax[1].plot(va2, color=GREEN, lw=1.4, label="validation, L2 α = 1")
    ax[1].plot(tr2, color=GREEN, lw=1, ls="--", label="training, L2 α = 1")
    ax[1].set_yscale("log"); ax[1].set_xlabel("epoch"); ax[1].set_title("An L2 penalty flattens the validation curve")
    ax[1].legend()
    save(fig, "overfitting")
    S["overfit"] = dict(best_epoch=best + 1, val_min=r3(va[best]), val_last=r3(va[-1]), train_last=r3(tr[-1]),
                        auc_at_best=r3(te_auc[best]), auc_last=r3(te_auc[-1]), l2_val_last=r3(va2[-1]),
                        l2_val_min=r3(va2.min()), l2_auc_last=r3(te_auc2[-1]), n_train=len(ytr2))


# =====================================================================
# 11 · variability across seeds
# =====================================================================
def fig_seeds():
    X, y = tabular(1500, 5)
    Xte, yte = tabular(20000, 998)
    cfgs = {"MLP 16": (16,), "MLP 64-64": (64, 64), "MLP 256-256-256": (256, 256, 256)}
    res = {}
    for k, h in cfgs.items():
        v = []
        for s in range(20):
            pre = make_pipeline(FunctionTransformer(lambda X: np.c_[X[:, :3], np.log(X[:, 3:4]), X[:, 4:]]), StandardScaler())
            m = make_pipeline(pre, MLPClassifier(hidden_layer_sizes=h, alpha=1e-3, early_stopping=True, max_iter=500, random_state=s)).fit(X, y)
            v.append(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))
        res[k] = np.array(v)
    gb = roc_auc_score(yte, HistGradientBoostingClassifier(random_state=0).fit(X, y).predict_proba(Xte)[:, 1])
    lr = roc_auc_score(yte, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y).predict_proba(Xte)[:, 1])
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    bp = ax.boxplot(list(res.values()), widths=0.5, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor(BLUE); patch.set_alpha(0.3)
    for i, v in enumerate(res.values()):
        ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=12, color=BLUE)
    ax.axhline(gb, color=ORANGE, ls="--", lw=1.3, label=f"gradient boosting (default) {gb:.3f}")
    ax.axhline(lr, color=INK2, ls=":", lw=1.3, label=f"logistic regression {lr:.3f}")
    ax.set_xticks(range(1, 4)); ax.set_xticklabels(list(res)); ax.set_ylabel("test AUC")
    ax.set_title("Same data and split, 20 seeds per architecture"); ax.legend(loc="lower right")
    save(fig, "seed_variability")
    S["seeds"] = {k: dict(mean=r3(v.mean()), sd=r3(v.std()), min=r3(v.min()), max=r3(v.max())) for k, v in res.items()}
    S["seeds"]["gb"] = r3(gb); S["seeds"]["logreg"] = r3(lr)


# =====================================================================
# 13 · time series: backtesting an MLP with lags against simple baselines
# =====================================================================
def fig_ts():
    rng = np.random.default_rng(21)
    T = 144
    t = np.arange(T)
    y = 100 + 0.4 * t + 12 * np.sin(2 * np.pi * t / 12) + 5 * np.cos(4 * np.pi * t / 12) + np.cumsum(rng.normal(0, 1.5, T)) + rng.normal(0, 3, T)
    L, H = 12, 12
    def feats(series, end):
        return np.r_[series[end - L:end], (end % 12) / 12]
    origins = list(range(84, T - H + 1, 12))
    err = {"seasonal naive": [], "linear AR (12 lags)": [], "MLP (12 lags)": []}
    scale_all = []
    last = None
    for o in origins:
        tr = y[:o]
        scale = np.mean(np.abs(tr[12:] - tr[:-12])); scale_all.append(scale)
        snaive = np.r_[[tr[o - 12 + (h % 12)] for h in range(H)]]
        Xd = np.array([feats(tr, e) for e in range(L, o)]); yd = tr[L:o]
        # direct differencing: model the change vs 12 months earlier (removes trend for the MLP)
        yd_d = yd - tr[np.arange(L, o) - 12]
        preds = {}
        for name, mdl in [("linear AR (12 lags)", Ridge(1.0)),
                          ("MLP (12 lags)", make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=3000, random_state=0, alpha=1e-2)))]:
            mdl.fit(Xd, yd_d)
            hist = list(tr)
            for h in range(H):
                e = len(hist)
                hist.append(hist[e - 12] + mdl.predict(feats(np.array(hist), e)[None])[0])
            preds[name] = np.array(hist[o:o + H])
        preds["seasonal naive"] = snaive
        for k in err:
            err[k].append(np.mean(np.abs(preds[k] - y[o:o + H])) / scale)
        last = (o, preds)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax[0].plot(t, y, color=INK, lw=1.3, label="series")
    o, preds = last
    TSC = {"seasonal naive": GREEN, "linear AR (12 lags)": BLUE, "MLP (12 lags)": ORANGE}
    for k, p in preds.items():
        ax[0].plot(np.arange(o, o + H), p, color=TSC[k], lw=1.6, label=k)
    for oo in origins:
        ax[0].axvline(oo, color=GRID, lw=1)
    ax[0].set_xlabel("month"); ax[0].set_title("Expanding-window backtest: 5 origins, horizon 12"); ax[0].legend(fontsize=8.5)
    ks = list(err)
    ax[1].bar(range(3), [np.mean(err[k]) for k in ks], yerr=[np.std(err[k]) for k in ks], color=[TSC[k] for k in ks], width=0.55, capsize=4)
    for i, k in enumerate(ks):
        ax[1].text(i, np.mean(err[k]) + np.std(err[k]) + 0.03, f"{np.mean(err[k]):.2f}", ha="center", fontsize=9)
    ax[1].axhline(1, color=INK2, ls=":", lw=1)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["seasonal\nnaive", "linear AR\n(12 lags)", "MLP\n(12 lags)"])
    ax[1].set_ylabel("MASE (mean ± SD over origins)"); ax[1].set_title("Compare against the simple forecasts")
    save(fig, "ts_backtest")
    S["ts"] = {k: dict(mean=r3(np.mean(v)), sd=r3(np.std(v))) for k, v in err.items()}
    S["ts"]["origins"] = len(origins)


if __name__ == "__main__":
    import sys
    only = set(sys.argv[1:])
    stats_path = os.path.join(OUT, "stats.json")
    if os.path.exists(stats_path):
        S.update(json.load(open(stats_path)))
    steps = [fig_relu_fold, fig_xor, fig_pentagram, fig_scaling, fig_leakage, fig_lr, fig_overfit,
             fig_tabular, fig_seeds, fig_ts]
    keras_steps = [fig_regions, fig_star_problem, fig_width_sweep, fig_gallery, fig_origami, fig_deep]
    if E.missing():
        print(f"{len(E.missing())} Keras jobs not cached yet: run `python experiments.py` first; skipping the star figures")
        keras_steps = []
    for f in steps + keras_steps:
        if not only or f.__name__ in only:
            f()
            with open(stats_path, "w") as fh:
                json.dump(S, fh, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("stats.json written")
