"""Keras experiments on the star problem (the same setup as the star/origami lab).

Each experiment is a "job": build a network, train it, store its weights, history and metrics
in ./cache/. Jobs that are already cached are skipped, so generate_plots.py can be re-run cheaply.

Usage:  python experiments.py [n_workers]     -> trains every missing job (default: 3 workers)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)

import numpy as np

# ---------------------------------------------------------------- data (identical to the lab)

def star_radius(th):
    return 0.45 + 0.18 * np.cos(5 * th) + 0.05 * np.sin(10 * th)


def make_star(n=8000, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2)).astype("float32")
    r = np.hypot(X[:, 0], X[:, 1])
    th = np.arctan2(X[:, 1], X[:, 0])
    y = (r < star_radius(th)).astype("float32")
    return X, y


def star_outline(n=600):
    th = np.linspace(-np.pi, np.pi, n)
    r = star_radius(th)
    return r * np.cos(th), r * np.sin(th)


def star_tips():
    th = np.linspace(-np.pi, np.pi, 20000, endpoint=False)
    r = star_radius(th)
    i = [k for k in range(len(th)) if r[k] > r[k - 1] and r[k] >= r[(k + 1) % len(th)]]
    T = np.c_[r[i] * np.cos(th[i]), r[i] * np.sin(th[i])]
    return T[np.argsort(np.arctan2(T[:, 1], T[:, 0]))]


def pentagram_weights(steepness=40.0, scale=8.0, spread=1.15):
    """Hand-built 10-unit star (pentagram_net in the lab): 5 lines, 2 ReLUs per line forming a
    step, output = count of steps minus 3.5 (inside at least 4 of the 5 lines)."""
    T = star_tips() * spread
    W, b, v = [], [], []
    for i in range(5):
        p, q = T[i], T[(i + 2) % 5]
        d = q - p
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        if n @ (-p) < 0:
            n = -n
        c = -(n @ p)
        W += [steepness * n, steepness * n]
        b += [steepness * c + 0.5, steepness * c - 0.5]
        v += [scale, -scale]
    return (np.array(W).T.astype("float32"), np.array(b, "float32"),
            np.array(v, "float32")[:, None], np.array([-3.5 * scale], "float32"))


G = 300
_xx, _yy = np.meshgrid(np.linspace(-1, 1, G), np.linspace(-1, 1, G))
GRID = np.c_[_xx.ravel(), _yy.ravel()].astype("float32")

# ---------------------------------------------------------------- job list

def jobs():
    J = []
    for units in [2, 3, 4, 5, 6, 8, 10, 16, 32]:          # default recipe sweep (lab TODO 1)
        for seed in range(3):
            J.append(dict(kind="shallow", recipe="default", units=units, seed=seed))
    for units, seeds in [(10, range(5)), (16, range(3)), (32, range(3)), (48, range(3))]:  # tuned recipe
        for seed in seeds:
            J.append(dict(kind="shallow", recipe="v2", units=units, seed=seed))
    for recipe in ["biasonly", "schedonly"]:                 # ablation of the tuned recipe, 32 units
        for seed in range(3):
            J.append(dict(kind="shallow", recipe=recipe, units=32, seed=seed))
    for seed in range(4, 9):                                 # paired-crease init (structure only)
        J.append(dict(kind="pairs", recipe="v2", units=10, seed=seed))
    for blocks in [1, 3, 6, 10]:                             # plain vs residual (lab TODO 2)
        for residual in [True, False]:
            for seed in range(3):
                J.append(dict(kind="deep", recipe="default", blocks=blocks, residual=residual, seed=seed))
    return J


def key(j):
    if j["kind"] == "deep":
        return f"deep_b{j['blocks']}_{'res' if j['residual'] else 'plain'}_s{j['seed']}"
    return f"{j['kind']}_{j['recipe']}_u{j['units']}_s{j['seed']}"

# ---------------------------------------------------------------- models (Keras 3)

def build(j):
    import keras
    from keras import layers
    keras.utils.set_random_seed(j["seed"])
    inp = layers.Input((2,))
    if j["kind"] in ("shallow", "pairs"):
        kw = {}
        if j["recipe"] in ("v2", "biasonly") and j["kind"] == "shallow":
            kw["bias_initializer"] = keras.initializers.RandomUniform(-1, 1)
        h = layers.Dense(j["units"], activation="relu", name="hidden", **kw)(inp)
        out = layers.Dense(1, activation="sigmoid", name="output")(h)
        m = keras.Model(inp, out, name=key(j))
        if j["kind"] == "pairs":                       # 5 random lines, 2 ReLUs each, output counts steps
            rng = np.random.default_rng(j["seed"])
            W, b, v = [], [], []
            for _ in range(5):
                a = rng.uniform(0, 2 * np.pi)
                n = np.array([np.cos(a), np.sin(a)])
                c = rng.uniform(0.2, 0.6)
                k = 10.0
                W += [k * n, k * n]
                b += [k * c + 0.5, k * c - 0.5]
                v += [2.0, -2.0]
            m.get_layer("hidden").set_weights([np.array(W).T.astype("float32"), np.array(b, "float32")])
            m.get_layer("output").set_weights([np.array(v, "float32")[:, None], np.array([-7.0], "float32")])
        return m
    width, x = 8, None
    x = layers.Dense(width, activation="relu", name="input_dense")(inp)
    for b in range(1, j["blocks"] + 1):
        h = layers.Dense(width, activation="relu", name=f"block{b}_dense1")(x)
        h = layers.Dense(width, name=f"block{b}_dense2")(h)
        if j["residual"]:
            h = layers.Add(name=f"block{b}_add")([h, x])
        x = layers.ReLU(name=f"block{b}_out")(h)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)
    return keras.Model(inp, out, name=key(j))


def pentagram_model():
    import keras
    m = build(dict(kind="shallow", recipe="default", units=10, seed=0))
    W, b, v, c = pentagram_weights()
    m.get_layer("hidden").set_weights([W, b])
    m.get_layer("output").set_weights([v, c])
    return m


def fit(m, j, X, y):
    import keras
    if j["recipe"] in ("default", "biasonly"):       # lab default: Adam(0.01), 200 epochs, batch 256
        epochs = 200
        opt = keras.optimizers.Adam(0.01)
    else:                                            # tuned recipe (v2, schedonly): cosine decay from 0.02, 1000 epochs
        epochs = 1000
        steps = epochs * (int(len(X) * 0.8) // 256 + 1)
        opt = keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(0.02, steps, alpha=0.01))
    m.compile(optimizer=opt, loss="binary_crossentropy")
    h = m.fit(X, y, epochs=epochs, batch_size=256, verbose=0, validation_split=0.2)
    return h.history


def relu_layers(m):
    import keras
    out = []
    for l in m.layers:
        act = getattr(l, "activation", None)
        if isinstance(l, keras.layers.ReLU) or (act is not None and getattr(act, "__name__", "") == "relu"):
            out.append(l)
    return out


def region_ids(m):
    """On/off pattern of every ReLU on the 300 x 300 grid; one id per flat (linear) piece."""
    import keras
    sub = keras.Model(m.inputs, [l.output for l in relu_layers(m)])
    acts = sub.predict(GRID, verbose=0, batch_size=8192)
    acts = acts if isinstance(acts, list) else [acts]
    pattern = np.concatenate([(a > 0) for a in acts], axis=1)
    _, ids = np.unique(pattern, axis=0, return_inverse=True)
    return ids.ravel()


def iou(m, X, y):
    p = m.predict(X, verbose=0, batch_size=4096).ravel() > 0.5
    t = y > 0.5
    return float((p & t).sum() / max((p | t).sum(), 1))


def run(j):
    k = key(j)
    path = os.path.join(CACHE, k + ".json")
    if os.path.exists(path):
        return k
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    X, y = make_star(8000, 42)
    Xt, yt = make_star(4000, 7)
    m = build(j)
    hist = fit(m, j, X, y)
    res = dict(job=j, key=k, iou=iou(m, Xt, yt), params=int(m.count_params()),
               loss=[float(v) for v in hist["loss"]], val_loss=[float(v) for v in hist["val_loss"]],
               regions=int(region_ids(m).max() + 1))
    np.savez(os.path.join(CACHE, k + ".npz"), *m.get_weights())
    with open(path, "w") as fh:
        json.dump(res, fh)
    print(k, round(res["iou"], 3), flush=True)
    return k


def load(j):
    """Returns (model with trained weights, result dict)."""
    k = key(j)
    res = json.load(open(os.path.join(CACHE, k + ".json")))
    m = build(j)
    w = np.load(os.path.join(CACHE, k + ".npz"))
    m.set_weights([w[f"arr_{i}"] for i in range(len(w.files))])
    return m, res


def result(j):
    return json.load(open(os.path.join(CACHE, key(j) + ".json")))


def missing():
    return [j for j in jobs() if not os.path.exists(os.path.join(CACHE, key(j) + ".json"))]


if __name__ == "__main__":
    import multiprocessing as mp
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    todo = missing()
    # longest jobs first so the pool finishes evenly
    todo.sort(key=lambda j: -(1000 if j["recipe"] in ("v2", "schedonly") else 200) * (1 + j.get("blocks", 0)))
    print(len(todo), "jobs to run", flush=True)
    with mp.get_context("spawn").Pool(n) as pool:
        for k in pool.imap_unordered(run, todo):
            pass
    print("done", flush=True)
