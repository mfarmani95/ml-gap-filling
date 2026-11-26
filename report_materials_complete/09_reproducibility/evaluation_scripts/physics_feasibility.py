"""Phase A: physical-feasibility audit of tank balances and actuator-flow responses.

2015 normal-v1 TRAINING period only (84 h). No validation, test, 2020/2023 or attack data.

  OPENBLAS_NUM_THREADS=16 PYTHONPATH=src .venv/bin/python scripts/physics_feasibility.py

Writes reports/swat/physics-phase-20261123/feasibility/:
  tank_fits.csv            per tank x horizon x model: fold-wise and pooled fit statistics
  tank_lag_scan.csv        cross-validated skill vs flow-to-level lag
  tank_modes.csv           residual statistics by operating mode
  actuator_events.csv      transition counts and types per actuator/group
  actuator_response.csv    step-response delay / time constant / steady levels
  actuator_model_cv.csv    held-out skill of first-order-with-delay vs static and mean models
  figures/f*.png
and ../physics_parameters.csv (selected parameters with units, fitting period, validity).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from swat_gapfill import plotstyle as ps
from swat_gapfill.gnn.data import load_plant

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "reports/swat/physics-phase-20261123"
OUT = PHASE / "feasibility"
FOLDS = 6
HORIZONS = (60, 300, 900)
STRIDE = 60
TANKS = {  # tank: (level, inflow, outflow)
    "T101": ("LIT101", "FIT101", "FIT201"),
    "T301": ("LIT301", "FIT201", "FIT301"),
    "T401": ("LIT401", "FIT301", "FIT401"),
}
# Inflow gates found in the audit: UF permeate (FIT301) reaches T401 only while MV302 is open;
# with MV302 closed and P302 running it goes to drain (UF flush/backwash sequence).
INFLOW_GATE = {"T401": lambda f: (f.MV302 == 2).to_numpy()}
GATE_VARIANTS = ("as_documented", "gated")
ACT = {  # relation: (flow, description, function of the frame giving the 0/1 "on" state)
    "MV101->FIT101": ("FIT101", "MV101 open", lambda f: f.MV101 == 2),
    "AG_transfer->FIT201": (
        "FIT201",
        "P101 on and MV201 open",
        lambda f: (f.P101 == 2) & (f.MV201 == 2),
    ),
    "P302->FIT301": (
        "FIT301",
        "P302 on (MV302 closing does not stop the flow)",
        lambda f: f.P302 == 2,
    ),
    "AG_backwash->FIT601": ("FIT601", "P602 on (MV301, MV303 co-switch)", lambda f: f.P602 == 2),
}
SEED = 20261123
STABLE_AFTER = {
    "AG_backwash->FIT601": 15
}  # seconds after a switch counted as steady (pulses ~31 s)


def load_frame():
    plant = load_plant()
    start, stop = plant.periods["train"]
    v = plant.values[start:stop, :51].astype(float).copy()
    s = plant.sensor[:51]
    v[:, s] = v[:, s] * plant.scale[:51][s].astype(float) + plant.mean[:51][s].astype(float)
    return pd.DataFrame(v, columns=plant.nodes[:51]), plant


# --------------------------------------------------------------------------- tanks


def windows(n, h, lag=0, stride=STRIDE, margin=200):
    """Window starts t so that [t-lag, t+h-lag) and [t, t+h] are inside the data."""
    lo, hi = margin, n - h - margin
    return np.arange(lo, hi, stride)


def tank_design(f, tank, h, lag=0, gated=True):
    lvl, qin, qout = TANKS[tank]
    L, qi, qo = f[lvl].to_numpy(), f[qin].to_numpy(), f[qout].to_numpy()
    if gated and tank in INFLOW_GATE:
        qi = qi * INFLOW_GATE[tank](f)
    ci, co = np.r_[0, np.cumsum(qi)], np.r_[0, np.cumsum(qo)]
    t = windows(len(f), h, lag)
    a, b = t - lag, t + h - lag  # flow integration interval (seconds; flow per second step)
    dL = L[t + h] - L[t]
    Iin, Iout = ci[b] - ci[a], co[b] - co[a]
    return t, dL, Iin, Iout


def huber_fit(x, y, intercept, nonneg):
    """Robust linear fit y ~ x @ beta (+ c); returns params. x: (n, k)."""
    k = x.shape[1]
    scale = 1.4826 * np.median(np.abs(y - np.median(y))) + 1e-9

    def res(p):
        pred = x @ p[:k] + (p[k] if intercept else 0)
        return pred - y

    p0 = np.zeros(k + intercept)
    ls = np.linalg.lstsq(
        np.column_stack([x] + ([np.ones(len(y))] if intercept else [])), y, rcond=None
    )[0]
    p0[:] = ls
    lb = np.full(k + intercept, -np.inf)
    if nonneg:
        lb[:k] = 0
        p0[:k] = np.maximum(p0[:k], 1e-9)
    r = least_squares(res, p0, loss="huber", f_scale=scale, bounds=(lb, np.inf))
    return r.x


def cv_eval(x, y, block, intercept, nonneg):
    """Leave-one-block-out predictions; returns held-out residuals and per-fold params."""
    res = np.full(len(y), np.nan)
    params = []
    for b in np.unique(block):
        test = block == b
        p = huber_fit(x[~test], y[~test], intercept, nonneg) if x.shape[1] else np.zeros(intercept)
        pred = (x[test] @ p[: x.shape[1]] if x.shape[1] else 0) + (p[-1] if intercept else 0)
        res[test] = y[test] - pred
        params.append(p)
    return res, np.array(params)


def stats(res, y):
    sst = np.sum((y - y.mean()) ** 2)
    return {
        "n": int(len(y)),
        "r2_cv": float(1 - np.sum(res**2) / sst),
        "rmse": float(np.sqrt(np.mean(res**2))),
        "mae": float(np.mean(np.abs(res))),
        "bias": float(np.mean(res)),
        "p95_abs": float(np.percentile(np.abs(res), 95)),
        "p99_abs": float(np.percentile(np.abs(res), 99)),
        "robust_sd": float(1.4826 * np.median(np.abs(res - np.median(res)))),
    }


def tank_modes(f, tank):
    """Operating mode per second for a tank (from observed actuator states)."""
    inflow_on = {
        "T101": f.MV101 == 2,
        "T301": (f.P101 == 2) & (f.MV201 == 2),
        "T401": (f.P302 == 2) & (f.MV302 == 2),
    }[tank]
    outflow_on = {
        "T101": (f.P101 == 2) & (f.MV201 == 2),
        "T301": (f.P302 == 2) & (f.MV302 == 2),
        "T401": pd.Series(True, index=f.index),
    }[tank]
    mode = np.where(inflow_on, "in", "-") + np.where(outflow_on, "+out", "")
    mode = pd.Series(mode).str.replace("^-\\+", "", regex=True).replace({"-": "idle"})
    backwash = f.P602 == 2
    transit = (f[["MV101", "MV201", "MV301", "MV302", "MV303", "MV304"]] == 0).any(axis=1)
    mode = mode.where(~backwash, mode + "|backwash")
    return mode.where(~transit, "valve_transit")


def tank_analysis(f, block_of_row):
    fits, lag_rows, mode_rows, best = [], [], [], {}
    rng = np.random.default_rng(SEED)
    for tank, (lvl, qin, qout) in TANKS.items():
        # lag scan at 300 s with the shared-coefficient + intercept model
        for lag in range(-60, 121, 5):
            t, dL, Ii, Io = tank_design(f, tank, 300, lag)
            blk = block_of_row[t]
            ok = blk == block_of_row[np.minimum(t + 300, len(f) - 1)]
            res, _ = cv_eval((Ii - Io)[ok, None], dL[ok], blk[ok], True, True)
            lag_rows.append({"tank": tank, "lag_s": lag, **stats(res, dL[ok])})
        lags = pd.DataFrame([r for r in lag_rows if r["tank"] == tank])
        lag = int(lags.loc[lags.r2_cv.idxmax(), "lag_s"])
        best[tank] = {"lag_s": lag}
        if tank in INFLOW_GATE:  # transparency: the as-documented (ungated) balance
            for h in HORIZONS:
                t, dL, Ii, Io = tank_design(f, tank, h, lag, gated=False)
                blk = block_of_row[t]
                ok = blk == block_of_row[np.minimum(t + h, len(f) - 1)]
                res, params = cv_eval((Ii - Io)[ok, None], dL[ok], blk[ok], True, True)
                fits.append(
                    {
                        "tank": tank,
                        "horizon_s": h,
                        "model": "shared_alpha+b UNGATED",
                        "lag_s": lag,
                        **stats(res, dL[ok]),
                        "alpha_mean": float(params[:, 0].mean()),
                        "b_mean_per_s": float(params[:, -1].mean() / h),
                    }
                )
        for h in HORIZONS:
            t, dL, Ii, Io = tank_design(f, tank, h, lag)
            blk = block_of_row[t]
            ok = blk == block_of_row[np.minimum(t + h, len(f) - 1)]
            t, dL, Ii, Io, blk = t[ok], dL[ok], Ii[ok], Io[ok], blk[ok]
            models = {
                "persistence": (np.empty((len(t), 0)), False),
                "shared_alpha": ((Ii - Io)[:, None], False),
                "shared_alpha+b": ((Ii - Io)[:, None], True),
                "separate_alpha+b(diag)": (np.column_stack([Ii, -Io]), True),
            }
            for name, (x, icpt) in models.items():
                if name == "persistence":
                    res = dL.copy()
                    params = np.zeros((FOLDS, 1))
                else:
                    res, params = cv_eval(x, dL, blk, icpt, True)
                row = {"tank": tank, "horizon_s": h, "model": name, "lag_s": lag, **stats(res, dL)}
                if name != "persistence":
                    row["alpha_mean"] = float(params[:, 0].mean())
                    row["alpha_min"] = float(params[:, 0].min())
                    row["alpha_max"] = float(params[:, 0].max())
                    if icpt:
                        row["b_mean_per_s"] = float(params[:, -1].mean() / h)
                    if name.startswith("separate"):
                        row["alpha_out_mean"] = float(params[:, 1].mean())
                fits.append(row)
            # nulls: same model with flows from a circularly shifted copy (>= 3 h) or another tank
            shifted = []
            for s in rng.integers(3 * 3600, len(f) - 3 * 3600, size=5):
                g = f.copy()
                g[[qin, qout]] = np.roll(f[[qin, qout]].to_numpy(), s, axis=0)
                _, _, Ii_s, Io_s = tank_design(g, tank, h, lag)
                res, _ = cv_eval((Ii_s - Io_s)[ok, None], dL, blk, True, True)
                shifted.append(stats(res, dL)["r2_cv"])
            fits.append(
                {
                    "tank": tank,
                    "horizon_s": h,
                    "model": "null:shifted_flows(mean of 5)",
                    "lag_s": lag,
                    "r2_cv": float(np.mean(shifted)),
                    "n": int(len(dL)),
                }
            )
            other = {"T101": "T401", "T301": "T101", "T401": "T301"}[tank]
            g = f.copy()
            g[qin], g[qout] = f[TANKS[other][1]], f[TANKS[other][2]]
            _, _, Ii_o, Io_o = tank_design(g, tank, h, lag)
            res, _ = cv_eval((Ii_o - Io_o)[ok, None], dL, blk, True, True)
            fits.append(
                {
                    "tank": tank,
                    "horizon_s": h,
                    "model": f"null:flows_of_{other}",
                    "lag_s": lag,
                    **stats(res, dL),
                }
            )
            # residuals by operating mode (shared_alpha+b, pure-mode windows)
            res, params = cv_eval((Ii - Io)[:, None], dL, blk, True, True)
            mode = tank_modes(f, tank).to_numpy()
            start_mode, end_mode = mode[t], mode[np.minimum(t + h - 1, len(f) - 1)]
            win_mode = np.where(start_mode == end_mode, start_mode, "mixed")
            for m in np.unique(win_mode):
                sel = win_mode == m
                if sel.sum() >= 20:
                    mode_rows.append(
                        {"tank": tank, "horizon_s": h, "mode": m, **stats(res[sel], dL[sel])}
                    )
            best[tank][h] = {"res": res, "dL": dL, "pred": dL - res, "params": params}
    return pd.DataFrame(fits), pd.DataFrame(lag_rows), pd.DataFrame(mode_rows), best


# ------------------------------------------------------------------- actuator-flow


def first_order(target, tau, delay):
    """q[t] = q[t-1] + (1/tau) (target[t - delay] - q[t-1]) (1 s steps, causal)."""
    src = np.r_[np.full(delay, target[0]), target[: len(target) - delay]] if delay > 0 else target
    if tau <= 1:
        return src.astype(float)
    a = 1.0 / tau
    q = np.empty(len(src))
    q[0] = src[0]
    for k in range(1, len(src)):
        q[k] = q[k - 1] + a * (src[k] - q[k - 1])
    return q


def actuator_analysis(f, block_of_row):
    ev_rows, resp_rows, cv_rows, curves = [], [], [], {}
    for rel, (flow, desc, fn) in ACT.items():
        stable_after = STABLE_AFTER.get(rel, 120)
        u = fn(f).astype(int).to_numpy()
        q = f[flow].to_numpy()
        trans = np.flatnonzero(np.diff(u) != 0) + 1
        ups, downs = trans[u[trans] == 1], trans[u[trans] == 0]
        ev_rows.append(
            {
                "relation": rel,
                "state": desc,
                "on_fraction": float(u.mean()),
                "on_events": int(len(ups)),
                "off_events": int(len(downs)),
            }
        )
        # raw transition types of the member actuators
        for a in [
            c
            for c in ("MV101", "P101", "MV201", "P302", "MV302", "P602", "MV301", "MV303")
            if c in rel
            or (rel.startswith("AG_transfer") and c in ("P101", "MV201"))
            or (rel.startswith("AG_backwash") and c in ("P602", "MV301", "MV303"))
        ]:
            s = f[a].to_numpy().astype(int)
            k = np.flatnonzero(np.diff(s) != 0) + 1
            types = pd.Series([f"{s[i - 1]}->{s[i]}" for i in k]).value_counts().to_dict()
            dur0 = np.diff(np.r_[0, (s == 0).astype(int), 0])
            runs0 = np.flatnonzero(dur0 == -1) - np.flatnonzero(dur0 == 1)
            ev_rows.append(
                {
                    "relation": rel,
                    "state": f"member {a}",
                    "transition_types": json.dumps(types),
                    "median_transit_s": float(np.median(runs0)) if len(runs0) else 0.0,
                }
            )
        # event-aligned responses
        win = np.arange(-60, 601) if stable_after >= 120 else np.arange(-20, 81)
        for kind, idx in (("on", ups), ("off", downs)):
            idx = idx[(idx > 60) & (idx < len(q) - 601)]
            mat = q[idx[:, None] + win[None, :]]
            curves[(rel, kind)] = (
                win,
                np.median(mat, axis=0),
                np.percentile(mat, [10, 90], axis=0),
            )
            if stable_after >= 120:
                before, after = np.median(mat[:, :60]), np.median(mat[:, -120:])
            else:  # short pulses: steady level 15-30 s after the switch
                before = np.median(mat[:, :20])
                after = np.median(mat[:, (win >= 15) & (win < 30)])
            step = after - before
            med = np.median(mat, axis=0)
            frac = (med - before) / step if step != 0 else np.zeros_like(med)
            post = win >= 0

            def first(level):
                hit = np.flatnonzero(post & (frac >= level))
                return float(win[hit[0]]) if len(hit) else np.nan

            resp_rows.append(
                {
                    "relation": rel,
                    "event": kind,
                    "events": int(len(idx)),
                    "flow_before": float(before),
                    "flow_after": float(after),
                    "t10_s": first(0.1),
                    "t50_s": first(0.5),
                    "t63_s": first(0.632),
                    "t90_s": first(0.9),
                }
            )
        # steady levels and noise in stable periods (>= 120 s after a switch)
        since = np.zeros(len(u), dtype=int)
        last = -(10**9)
        tset = set(trans.tolist())
        for k in range(len(u)):
            if k in tset:
                last = k
            since[k] = k - last
        stable = since >= stable_after
        q_on = float(np.median(q[stable & (u == 1)])) if (stable & (u == 1)).any() else np.nan
        q_off = float(np.median(q[stable & (u == 0)])) if (stable & (u == 0)).any() else np.nan
        sd_on = float(np.std(q[stable & (u == 1)])) if (stable & (u == 1)).any() else np.nan
        sd_off = float(np.std(q[stable & (u == 0)])) if (stable & (u == 0)).any() else np.nan
        # blocked CV of first-order-with-delay; grid over delay and tau, levels from training folds
        grid_d = list(range(0, 61, 5))
        grid_tau = [1, 5, 10, 20, 30, 45, 60, 90]
        blk = block_of_row
        best_by_fold = []
        sse = {"mean": 0.0, "static": 0.0, "first_order": 0.0, "persistence_60s": 0.0}
        sse_tr = {k: 0.0 for k in sse}
        sst = 0.0
        for b in range(FOLDS):
            train, test = blk != b, blk == b
            lv_on = np.median(q[train & stable & (u == 1)])
            lv_off = np.median(q[train & stable & (u == 0)])
            target = np.where(u == 1, lv_on, lv_off)
            scores = {}
            sub = np.flatnonzero(train)[::5]
            for d in grid_d:
                for tau in grid_tau:
                    pred = first_order(target, tau, d)
                    scores[(d, tau)] = np.mean((pred[sub] - q[sub]) ** 2)
            d, tau = min(scores, key=scores.get)
            best_by_fold.append((d, tau, lv_on, lv_off))
            pred = first_order(target, tau, d)
            yt = q[test]
            sse["first_order"] += np.sum((pred[test] - yt) ** 2)
            sse["static"] += np.sum((target[test] - yt) ** 2)
            sse["mean"] += np.sum((q[train].mean() - yt) ** 2)
            sst += np.sum((yt - yt.mean()) ** 2)
            trn = test & (since < 300)  # transitions: first 5 min after a switch
            sse_tr["first_order"] += np.sum((pred[trn] - q[trn]) ** 2)
            sse_tr["static"] += np.sum((target[trn] - q[trn]) ** 2)
        d_all = [b[0] for b in best_by_fold]
        tau_all = [b[1] for b in best_by_fold]
        n_test = len(q)
        cv_rows.append(
            {
                "relation": rel,
                "flow": flow,
                "q_on": q_on,
                "q_off": q_off,
                "sd_stable_on": sd_on,
                "sd_stable_off": sd_off,
                "delay_s_folds": json.dumps(d_all),
                "tau_s_folds": json.dumps(tau_all),
                "delay_s": float(np.median(d_all)),
                "tau_s": float(np.median(tau_all)),
                "rmse_mean": float(np.sqrt(sse["mean"] / n_test)),
                "rmse_static": float(np.sqrt(sse["static"] / n_test)),
                "rmse_first_order": float(np.sqrt(sse["first_order"] / n_test)),
                "r2_static_cv": float(1 - sse["static"] / sst),
                "r2_first_order_cv": float(1 - sse["first_order"] / sst),
                "rmse_static_transitions": float(
                    np.sqrt(sse_tr["static"] / max(1, np.sum(since < 300)))
                ),
                "rmse_first_order_transitions": float(
                    np.sqrt(sse_tr["first_order"] / max(1, np.sum(since < 300)))
                ),
            }
        )
    return pd.DataFrame(ev_rows), pd.DataFrame(resp_rows), pd.DataFrame(cv_rows), curves


# ----------------------------------------------------------------------- figures


def figures(fits, lags, modes, best, curves, resp, f):
    out = OUT / "figures"
    ps.apply()
    fig, axes = plt.subplots(3, 3, figsize=(14, 12))
    for i, tank in enumerate(TANKS):
        for j, h in enumerate(HORIZONS):
            ax = axes[i, j]
            b = best[tank][h]
            ax.scatter(b["pred"], b["dL"], s=3, alpha=0.3, color=ps.BLUE)
            lim = [min(b["dL"].min(), b["pred"].min()), max(b["dL"].max(), b["pred"].max())]
            ax.plot(lim, lim, color=ps.INK2, lw=1)
            r = fits[
                (fits.tank == tank) & (fits.horizon_s == h) & (fits.model == "shared_alpha+b")
            ].iloc[0]
            ax.set_title(f"{tank}, {h} s: CV R² {r.r2_cv:.3f}, RMSE {r.rmse:.1f} mm", fontsize=9)
            if i == 2:
                ax.set_xlabel("α·∫(Qin − Qout)dt + b·H  (held-out, mm)")
            if j == 0:
                ax.set_ylabel(f"observed Δ{TANKS[tank][0]} (mm)")
    ps.caption(
        fig,
        "Training period only; leave-one-14 h-block-out predictions; shared α ≥ 0 per tank and one constant unresolved rate b (Huber fit).",
        y=0.0,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    ps.save(fig, out, "f1_tank_balance_scatter")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, tank in zip(axes, TANKS):
        for h, c in zip(HORIZONS, (ps.AQUA, ps.BLUE, ps.VIOLET)):
            r = best[tank][h]["res"]
            ax.hist(
                np.clip(r, -60, 60),
                bins=120,
                histtype="step",
                color=c,
                lw=1.5,
                label=f"{h} s",
                density=True,
            )
        ax.set_title(f"{tank}: held-out balance residual")
        ax.set_xlabel("residual (mm, clipped at ±60)")
        ax.legend()
    ps.save(fig, out, "f2_tank_residuals")

    fig, ax = plt.subplots(figsize=(7, 4))
    for tank, c in zip(TANKS, (ps.BLUE, ps.ORANGE, ps.AQUA)):
        part = lags[lags.tank == tank]
        ax.plot(part.lag_s, part.r2_cv, color=c, label=tank)
    ax.set_xlabel("flow-to-level lag (s; positive = level responds later)")
    ax.set_ylabel("CV R² at 300 s")
    ax.legend()
    ps.save(fig, out, "f3_tank_lag_scan")

    fig, axes = plt.subplots(2, 4, figsize=(17, 7))
    for j, rel in enumerate(ACT):
        for i, kind in enumerate(("on", "off")):
            ax = axes[i, j]
            win, med, (lo, hi) = curves[(rel, kind)]
            ax.fill_between(win, lo, hi, color=ps.BLUE, alpha=0.15, lw=0)
            ax.plot(win, med, color=ps.BLUE, lw=1.8)
            ax.axvline(0, color=ps.INK2, lw=0.8)
            r = resp[(resp.relation == rel) & (resp.event == kind)].iloc[0]
            ax.set_title(
                f"{rel}\n{kind}: n={r.events}, t50={r.t50_s:.0f} s, t90={r.t90_s:.0f} s", fontsize=9
            )
            ax.set_xlabel("s from transition")
    axes[0, 0].set_ylabel("flow (median, 10–90%)")
    axes[1, 0].set_ylabel("flow (median, 10–90%)")
    ps.save(fig, out, "f4_actuator_step_responses")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
    for ax, tank in zip(axes, TANKS):
        part = modes[(modes.tank == tank) & (modes.horizon_s == 300)].sort_values(
            "n", ascending=False
        )
        ax.barh(part["mode"], part.rmse, color=ps.BLUE)
        for y, (n, r) in enumerate(zip(part.n, part.rmse)):
            ax.text(r, y, f"  n={n}", va="center", fontsize=7)
        ax.set_title(f"{tank}: residual RMSE by mode (300 s)")
        ax.set_xlabel("RMSE (mm)")
    fig.tight_layout()
    ps.save(fig, out, "f5_tank_residual_by_mode")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f, plant = load_frame()
    n = len(f)
    block_of_row = np.minimum(np.arange(n) * FOLDS // n, FOLDS - 1)
    fits, lags, modes, best = tank_analysis(f, block_of_row)
    fits.to_csv(OUT / "tank_fits.csv", index=False)
    lags.to_csv(OUT / "tank_lag_scan.csv", index=False)
    modes.to_csv(OUT / "tank_modes.csv", index=False)
    events, resp, cv, curves = actuator_analysis(f, block_of_row)
    events.to_csv(OUT / "actuator_events.csv", index=False)
    resp.to_csv(OUT / "actuator_response.csv", index=False)
    cv.to_csv(OUT / "actuator_model_cv.csv", index=False)
    figures(fits, lags, modes, best, curves, resp, f)
    pd.set_option("display.width", 250)
    print(fits.round(4).to_string())
    print(modes[modes.horizon_s == 300].round(3).to_string())
    print(resp.round(1).to_string())
    print(cv.round(4).to_string())
    print(events.to_string())


if __name__ == "__main__":
    main()
