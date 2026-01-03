import os
import time
import json
import random
import numpy as np
import matplotlib.pyplot as plt

os.environ["DDE_BACKEND"] = "pytorch"

import deepxde as dde

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_fig(path: str, dpi: int = 200):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def load_npz_pair(train_path: str, test_path: str):
    dtr = np.load(train_path, allow_pickle=True)
    dte = np.load(test_path, allow_pickle=True)

    Xtr = (dtr["X"][0].astype(np.float32), dtr["X"][1].astype(np.float32))
    ytr = dtr["y"].astype(np.float32)

    Xte = (dte["X"][0].astype(np.float32), dte["X"][1].astype(np.float32))
    yte = dte["y"].astype(np.float32)

    return Xtr, ytr, Xte, yte


def subsample_cartesian_prod(X, y, m: int, nfunc: int | None, nx: int | None, seed: int = 0):
    Xb, Xt = X
    Xb = np.asarray(Xb)
    Xt = np.asarray(Xt)
    y = np.asarray(y)

    Nf_full = Xb.shape[0]
    m_full = Xb.shape[1]
    Nx_full = Xt.shape[0]

    if m > m_full:
        raise ValueError(f"m={m} > m_full={m_full} in dataset.")

    Xb_s = Xb[:, :m]

    if nfunc is None or nfunc >= Nf_full:
        func_idx = np.arange(Nf_full)
    else:
        rng = np.random.default_rng(seed)
        func_idx = rng.choice(Nf_full, size=nfunc, replace=False)
        func_idx.sort()
    Xb_s = Xb_s[func_idx, ...]

    if nx is None or nx >= Nx_full:
        x_idx = np.arange(Nx_full)
    else:
        rng = np.random.default_rng(seed + 12345)
        x_idx = rng.choice(Nx_full, size=nx, replace=False)
        x_idx.sort()
    Xt_s = Xt[x_idx, ...]

    if y.ndim == 2:
        y_s = y[func_idx][:, x_idx]
    elif y.ndim == 3:
        y_s = y[func_idx][:, x_idx, :]
    else:
        raise ValueError(f"Unexpected y.ndim={y.ndim}")

    return (Xb_s, Xt_s), y_s, func_idx, x_idx


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    yt = y_true.squeeze()
    yp = y_pred.squeeze()

    mse_all = float(np.mean((yp - yt) ** 2))

    eps = 1e-12
    num = np.linalg.norm((yp - yt), axis=1)
    den = np.linalg.norm(yt, axis=1) + eps
    rel = num / den
    mean_rel = float(np.mean(rel))
    max_rel = float(np.max(rel))

    return mse_all, mean_rel, max_rel


def plot_pred_examples(out_dir: str, Xt: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, k: int = 3):
    yt = y_true.squeeze()
    yp = y_pred.squeeze()

    Nf = yt.shape[0]
    k = min(k, Nf)
    idxs = np.linspace(0, Nf - 1, k, dtype=int)

    x = Xt.squeeze()

    plt.figure(figsize=(9, 3 * k))
    for j, i in enumerate(idxs, start=1):
        plt.subplot(k, 1, j)
        plt.plot(x, yt[i], label="true")
        plt.plot(x, yp[i], linestyle="--", label="pred")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(f"Test sample #{i}")
        plt.legend()
    save_fig(os.path.join(out_dir, "pred_examples.png"))


def plot_loss_history(out_dir: str, losshistory):
    dde.utils.plot_loss_history(losshistory)
    save_fig(os.path.join(out_dir, "loss.png"))
def run_one_experiment(
    X_train_full,
    y_train_full,
    X_test_full,
    y_test_full,
    cfg: dict,
    root_out: str = "results_inverse_sweep",
):
    ensure_dir(root_out)
    out_dir = os.path.join(root_out, cfg["name"])
    ensure_dir(out_dir)

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    (Xtr, ytr, _, _)= (None, None, None, None)
    (Xte, yte, _, _)= (None, None, None, None)

    (Xtr, ytr, _, _)= subsample_cartesian_prod(
        X_train_full, y_train_full,
        m=cfg["m"], nfunc=cfg["nfunc"], nx=cfg["nx"], seed=cfg.get("seed", 0)
    )
    (Xte, yte, _, _)= subsample_cartesian_prod(
        X_test_full, y_test_full,
        m=cfg["m"], nfunc=None, nx=cfg["nx"], seed=cfg.get("seed", 0)
    )

    data = dde.data.TripleCartesianProd(
        X_train=Xtr, y_train=ytr,
        X_test=Xte, y_test=yte
    )

    dim_x = Xtr[1].shape[1]
    branch_layers = cfg["branch_layers"]
    trunk_layers = cfg["trunk_layers"]

    if branch_layers[0] != cfg["m"]:
        raise ValueError(f"branch_layers[0]={branch_layers[0]} must equal m={cfg['m']}")
    if trunk_layers[0] != dim_x:
        raise ValueError(f"trunk_layers[0]={trunk_layers[0]} must equal dim_x={dim_x}")

    net = dde.nn.DeepONetCartesianProd(
        branch_layers,
        trunk_layers,
        cfg["activation"],
        "Glorot normal",
    )

    model = dde.Model(data, net)

    t0 = time.time()
    model.compile("adam", lr=cfg["lr"], metrics=["mean l2 relative error"])
    losshistory, train_state = model.train(iterations=cfg["iters"])
    train_seconds = time.time() - t0

    plot_loss_history(out_dir, losshistory)

    y_pred = model.predict(Xte)
    plot_pred_examples(out_dir, Xte[1], yte, y_pred, k=3)

    mse_all, mean_rel_l2, max_rel_l2 = compute_metrics(yte, y_pred)

    with open(os.path.join(out_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write(f"name: {cfg['name']}\n")
        f.write(f"mse_all: {mse_all:.8e}\n")
        f.write(f"mean_rel_l2: {mean_rel_l2:.8e}\n")
        f.write(f"max_rel_l2: {max_rel_l2:.8e}\n")
        f.write(f"train_seconds: {train_seconds:.2f}\n")

    return {
        "name": cfg["name"],
        "m": cfg["m"],
        "nfunc": cfg["nfunc"] if cfg["nfunc"] is not None else -1,
        "nx": cfg["nx"] if cfg["nx"] is not None else -1,
        "activation": cfg["activation"],
        "branch": "-".join(map(str, cfg["branch_layers"])),
        "trunk": "-".join(map(str, cfg["trunk_layers"])),
        "iters": cfg["iters"],
        "lr": cfg["lr"],
        "mse_all": mse_all,
        "mean_rel_l2": mean_rel_l2,
        "max_rel_l2": max_rel_l2,
        "train_seconds": train_seconds,
    }


def main():
    set_seed(42)

    X_train_full, y_train_full, X_test_full, y_test_full = load_npz_pair(
        "antiderivative_aligned_train.npz",
        "antiderivative_aligned_test.npz",
    )

    m_full = X_train_full[0].shape[1]
    nx_full = X_train_full[1].shape[0]
    dim_x = X_train_full[1].shape[1]
    nf_full = X_train_full[0].shape[0]
    print(f"[Dataset] nf_train={nf_full}, m_full={m_full}, nx_full={nx_full}, dim_x={dim_x}")

    m_list = [50, 100]
    nfunc_list = [200, None]
    nx_list = [50, None]
    iters = int(os.getenv("DDE_ITERS", "10000"))
    lr = float(os.getenv("DDE_LR", "0.001"))

    archs = [
        {"b": [None, 40, 40], "t": [None, 40, 40], "act": "relu"},
        {"b": [None, 64, 64], "t": [None, 64, 64], "act": "relu"},
        {"b": [None, 64, 64, 64], "t": [None, 64, 64, 64], "act": "relu"},
        {"b": [None, 64, 64], "t": [None, 64, 64], "act": "tanh"},
        {"b": [None, 64, 64], "t": [None, 64, 64], "act": "swish"},
    ]

    results = []
    root_out = "results_inverse_sweep"
    ensure_dir(root_out)

    exp_id = 0
    for m in m_list:
        if m > m_full:
            continue
        for nfunc in nfunc_list:
            if nfunc is not None and nfunc > nf_full:
                continue
            for nx in nx_list:
                if nx is not None and nx > nx_full:
                    continue
                for a in archs:
                    exp_id += 1
                    b_layers = a["b"].copy()
                    t_layers = a["t"].copy()
                    b_layers[0] = m
                    t_layers[0] = dim_x

                    b_desc = f"{b_layers[1]}x{len(b_layers)-2}"
                    t_desc = f"{t_layers[1]}x{len(t_layers)-2}"
                    nfunc_tag = "All" if nfunc is None else str(nfunc)
                    nx_tag = "All" if nx is None else str(nx)

                    name = f"DONet_b{b_desc}_t{t_desc}_{a['act']}_m{m}_Nf{nfunc_tag}_Nx{nx_tag}"

                    cfg = {
                        "name": name,
                        "m": m,
                        "nfunc": nfunc,
                        "nx": nx,
                        "branch_layers": b_layers,
                        "trunk_layers": t_layers,
                        "activation": a["act"],
                        "lr": lr,
                        "iters": iters,
                        "seed": 42,
                    }

                    print(f"\n[{exp_id}] Running: {name}")
                    try:
                        row = run_one_experiment(
                            X_train_full, y_train_full, X_test_full, y_test_full,
                            cfg, root_out=root_out
                        )
                        results.append(row)
                        print(f"  -> mse_all={row['mse_all']:.3e}, mean_rel_l2={row['mean_rel_l2']:.3e}")
                    except Exception as e:
                        print(f"  [ERROR] {name}: {e}")

    if results:
        import csv

        out_csv = os.path.join(root_out, "summary.csv")
        keys = list(results[0].keys())
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in results:
                w.writerow(r)
        print(f"\n[Saved] {out_csv}")
    else:
        print("\nNo successful runs. Please check dataset paths or configs.")


if __name__ == "__main__":
    main()
