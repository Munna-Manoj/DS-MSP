#!/usr/bin/env python3
"""
Is this camera model right for *my* lens and task?  A measurable framework.

Picking a camera model is usually done by reputation ("everyone uses Kannala-Brandt")
or by parameter count ("more params = more accurate"). Both are wrong often enough to
ruin a calibration. This script builds the choice *out of measurements* instead: six
diagnostics, each a number you can verify, that together tell you how closely a model
reproduces your lens under a given fit, whether its parameters are identifiable, what it
costs, and where its residual lands.

We run the whole battery on two reproducible Kannala-Brandt "ground-truth" lenses so the
answers are exact and need no download:

  * BENIGN    -- a mild ~170° lens with a smooth radial profile
  * DEMANDING -- a ~158° industrial lens with a strong theta^5 term

and compare two candidate models against each -- EUCM (6p) and Double Sphere (6p) -- with KB
itself as the reference. Every conclusion printed at the end is computed from this run's
numbers; a residual is a measured fit residual of ``adapt.convert`` under its default
initialisation and sampling, not a statement about what a model family can represent.

The six diagnostics (each maps to a question you actually have):
  A. FIT RESIDUAL    How closely does a conversion reproduce my lens? -> conversion RMS
  B. IDENTIFIABILITY Are the parameters pinned by the data?     -> Jacobian Gram condition #
  C. REDUNDANCY      Does an added parameter add a new DOF?     -> column collinearity |cos|
  D. CONSTRAINTS     Does a parameter bound change the residual? -> refit with the bound relaxed
  E. COST            What does it cost to project/unproject?    -> timing + operation class
  F. TASK WEIGHT     Where does my sampling put the error?      -> implicit angular weight

Companion: docs/explain/choosing_a_camera_model.md
           docs/explain/case_study_eucmplus_dsplus_kb.md (historical: EUCM+ and DS+ have since
           been removed from the shipped library)

Prereq: pip install -e .     (core only; no dataset needed)
Run:    python examples/10_evaluating_camera_models.py
"""
from __future__ import annotations

import textwrap
import time

import numpy as np

from ds_msp.adapt import convert
from ds_msp.models.registry import model_class

#: The reprojection error your task can accept (px). Change it to your own budget: the
#: verdicts printed at the end compare every residual against it.
TOL_PX = 0.5


def section(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


# --- two reproducible KB ground-truth lenses -------------------------------------
def kb_lens(name: str):
    KB = model_class("kb")
    if name == "benign":   # mild ~170° lens, 512x512
        p = [192.0, 192.0, 256.0, 256.0, 0.005, -0.003, -0.003, 0.002]
        return KB.from_params(np.array(p, float)), 512, 512, 170.0
    if name == "demanding":  # strong theta^5 term, ~158°, 2592x1800
        p = [995.3, 995.3, 1276.4, 876.0, 0.2388, -0.0256, -0.0921, 0.0299]
        return KB.from_params(np.array(p, float)), 2592, 1800, 158.0
    raise ValueError(name)


def radial(model, th):
    """Image radius (px from principal point) of rays at angles th (phi=0)."""
    rays = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)
    px, _ = model.project(rays)
    return np.hypot(px[:, 0] - model.cx, px[:, 1] - model.cy)


def shape_columns(model, idx, th):
    """Finite-difference d r(theta) / d p_i for each shape param index in `idx`."""
    p0 = model.params.copy()
    C = type(model)
    base = radial(model, th)
    cols = []
    for i in idx:
        h = 1e-4 * max(abs(p0[i]), 1e-3)
        dp = p0.copy()
        dp[i] += h
        cols.append((radial(C.from_params(dp), th) - base) / h)
    return np.stack(cols, axis=1)


# fit a candidate model to a KB ground-truth lens over its FOV (conversion residual)
def fit_to(kb, Tcls, W, H, fov):
    m, info = convert(kb, Tcls, width=W, height=H, max_fov_deg=fov, n_samples=1500,
                      n_restarts=6)
    return m, info["rms_px"]


CANDS = ["eucm", "ds"]
SHAPE_IDX = {"eucm": [4, 5], "ds": [4, 5]}
SHAPE_LBL = {"eucm": "alpha,beta", "ds": "xi,alpha"}
ALPHA_MAX = [1.0, 3.0, 8.0]


def run(lens_name: str) -> dict:
    """Print diagnostics A-D for one lens and return the numbers they measured."""
    kb, W, H, fov = kb_lens(lens_name)
    section(f"LENS = {lens_name.upper()}  ({W}x{H}, ~{fov:.0f}° FOV, KB ground truth)")
    th = np.deg2rad(np.linspace(1.0, fov / 2 - 1.0, 500))
    out: dict = {"name": lens_name, "fov": fov, "rms": {}, "cond": {}, "cos": {}, "resid": {}}

    # A. FIT RESIDUAL ------------------------------------------------------------
    print("A. FIT RESIDUAL — convert KB ground truth -> model, in-FOV reprojection RMS (px)")
    fitted = {}
    for n in CANDS:
        m, rms = fit_to(kb, model_class(n), W, H, fov)
        fitted[n] = m
        out["rms"][n] = rms
        print(f"     {n:9s} ({len(m.params)}p)  RMS = {rms:8.4f}")
    print(f"     read: compare each RMS with your tolerance (TOL_PX = {TOL_PX} px here). It is the")
    print("           residual of this conversion (its initialisation and sampling) over this FOV.")

    # B. IDENTIFIABILITY ---------------------------------------------------------
    print("\nB. IDENTIFIABILITY — shape-Jacobian Gram condition # (high => params not pinned)")
    for n in CANDS:
        J = shape_columns(fitted[n], SHAPE_IDX[n], th)
        s = np.linalg.svd(J.T @ J, compute_uv=False)
        out["cond"][n] = s[0] / s[-1]
        print(f"     {n:9s} cond = {s[0] / s[-1]:.2e}   singular values = "
              f"{np.array2string(s, precision=2)}   [{SHAPE_LBL[n]}]")
    print("     read: cond ~1e3 healthy; ~1e6+ a near-null direction; ~1e15+ rank-deficient.")

    # C. REDUNDANCY --------------------------------------------------------------
    print("\nC. REDUNDANCY — does the *last* shape param add a DOF the others don't span?")
    for n in CANDS:
        J = shape_columns(fitted[n], SHAPE_IDX[n], th)
        last = J[:, -1]
        rest = J[:, :-1]
        coef, *_ = np.linalg.lstsq(rest, last, rcond=None)
        resid = np.linalg.norm(last - rest @ coef) / np.linalg.norm(last)
        cos_prev = abs(rest[:, -1] @ last) / (np.linalg.norm(rest[:, -1]) * np.linalg.norm(last))
        out["cos"][n], out["resid"][n] = cos_prev, resid
        tag = SHAPE_LBL[n].split(",")[-1]
        print(f"     {n:9s} {tag:5s}: |cos with prev|={cos_prev:.4f}  "
              f"residual outside span(others)={resid:.3%}")
    print("     read: residual <1% means the new parameter is (nearly) redundant.")

    # D. CONSTRAINTS -------------------------------------------------------------
    print("\nD. CONSTRAINTS — does relaxing EUCM's alpha<=1 bound change its residual?")
    EUCM = model_class("eucm")
    lb, ub = EUCM.param_bounds()
    orig = EUCM.param_bounds
    sweep = []
    try:
        for amax in ALPHA_MAX:
            ub2 = ub.copy()
            ub2[4] = amax
            EUCM.param_bounds = staticmethod(lambda lb=lb, ub2=ub2: (lb, ub2))
            m, rms = fit_to(kb, EUCM, W, H, fov)
            sweep.append((amax, rms, float(m.params[4])))
            print(f"     EUCM alpha<= {amax:4.1f}   RMS = {rms:8.4f}   (fitted alpha={m.params[4]:.3f})")
    finally:
        EUCM.param_bounds = orig
    out["alpha_sweep"] = sweep
    out["kb_rms"] = fit_to(kb, model_class("kb"), W, H, fov)[1]
    print(f"     KB (4 shape DOF)      RMS = {out['kb_rms']:8.4f}")
    print("     read: a looser bound is a larger feasible set, so its best residual can only be")
    print("           lower or equal; a higher RMS at a looser bound is a local optimum of the fit.")
    return out


def cost_and_weight() -> dict:
    """Print diagnostics E and F and return the numbers they measured."""
    section("E + F  (lens-independent: operation cost and sampling weight)")
    kb, W, H, fov = kb_lens("demanding")
    rng = np.random.default_rng(0)
    P3 = rng.normal(size=(300000, 3))
    P3[:, 2] = np.abs(P3[:, 2]) + 0.3
    P3 /= np.linalg.norm(P3, axis=1, keepdims=True)
    gx, gy = np.meshgrid(np.linspace(2, W - 2, 400), np.linspace(2, H - 2, 400))
    PX = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(float)
    fitted = {"kb": kb}
    for n in CANDS:
        fitted[n], _ = fit_to(kb, model_class(n), W, H, fov)
    out: dict = {"unproject_ms": {}, "fov": fov}

    print("E. COST — project 300k rays / unproject 160k px (closed form vs Newton)")
    print(f"     {'model':9s} {'project ms':>11} {'unproject ms':>13} {'roundtrip px':>13} {'valid%':>7}")
    for n in ["kb", "eucm", "ds"]:
        m = fitted[n]
        t = time.perf_counter()
        for _ in range(3):
            m.project(P3)
        tp = (time.perf_counter() - t) / 3 * 1e3
        t = time.perf_counter()
        for _ in range(3):
            r, v = m.unproject(PX)
        tu = (time.perf_counter() - t) / 3 * 1e3
        out["unproject_ms"][n] = tu
        uv, ok = m.project(r)
        mk = v & ok
        rt = np.linalg.norm(uv[mk] - PX[mk], axis=1)
        print(f"     {n:9s} {tp:11.1f} {tu:13.1f} {np.median(rt):13.1e} {mk.mean() * 100:7.1f}")
    print("     read: KB unproject = Newton (exact, iterative); EUCM and DS = closed form.")

    print("\nF. TASK WEIGHT — implicit angular weight of uniform-pixel sampling, w(θ)=r·r'")
    th = np.deg2rad(np.linspace(0.5, fov / 2, 2000))
    r = radial(kb, th)
    rp = np.gradient(r, th)
    w = np.clip(r * rp, 0, None)
    cum = np.cumsum(w) / w.sum()
    half = np.searchsorted(th, np.deg2rad(fov / 4))
    out["inner_share"] = float(cum[half])
    print(f"     inner half-FOV (θ< {fov / 4:.0f}°) carries {cum[half] * 100:4.1f}% of the fit weight;"
          f"  outer half {100 - cum[half] * 100:4.1f}%")
    print("     read: pixel-uniform sampling puts most of the weight where this share says —")
    print("           match the sampling FOV to where your task uses the lens (convert max_fov_deg).")
    return out


def summary_lines(lenses: list, cost: dict, tol_px: float = TOL_PX) -> list:
    """The closing verdict, built only from the numbers this run measured."""
    lines = [f"  Tolerance used for the verdicts: TOL_PX = {tol_px} px (edit it at the top).",
             "  Residuals are conversion fits (adapt.convert, default initialisation) over the",
             "  full FOV of each lens; they measure this fit, not a limit of the model family."]
    t = cost["unproject_ms"]
    for res in lenses:
        rms = res["rms"]
        best = min(rms, key=rms.get)
        within = [n for n in CANDS if rms[n] <= tol_px]
        nums = " / ".join(f"{n} {rms[n]:.3g} px" for n in CANDS)
        lines.append(f"   - {res['name'].upper()} (~{res['fov']:.0f}°): A: {nums}; KB reference "
                     f"{res['kb_rms']:.3g} px; lowest residual: {best}.")
        if within:
            speed = ", ".join(f"{n} {t['kb'] / t[n]:.1f}x" for n in within if t[n] > 0)
            lines.append(f"     within {tol_px} px: {', '.join(within)}; unproject vs KB's Newton "
                         f"solve (E): {speed} faster.")
        else:
            lines.append(f"     no candidate is within {tol_px} px under this fit; KB reaches "
                         f"{res['kb_rms']:.3g} px here (the ground truth is a KB lens).")
        sweep = res["alpha_sweep"]
        r1 = sweep[0][1]
        amax_best, rbest, _ = min(sweep, key=lambda s: s[1])
        line = (f"     D: EUCM {r1:.3g} px at alpha<={sweep[0][0]:g}; lowest {rbest:.3g} px at "
                f"alpha<={amax_best:g}")
        worse = [(a, r) for (a, r, _), (_, rp, _) in zip(sweep[1:], sweep[:-1]) if r > rp + 1e-6]
        if worse:
            a, r = worse[0]
            line += (f"; alpha<={a:g} gave {r:.3g} px, higher than a tighter bound, so that fit "
                     "stopped in a local optimum")
        lines.append(line + ".")
    for n in CANDS:
        cond = " / ".join(f"{res['cond'][n]:.2g}" for res in lenses)
        cos = " / ".join(f"{res['cos'][n]:.3f}" for res in lenses)
        out_span = " / ".join(f"{res['resid'][n]:.0%}" for res in lenses)
        lines.append(f"   - {n} shape params ({SHAPE_LBL[n]}): B cond {cond}; C |cos| {cos}, "
                     f"{out_span} outside the other's span (per lens, in the order above).")
    lines.append(f"  F: pixel-uniform sampling gives the inner half-FOV {cost['inner_share']:.0%} "
                 "of the weight; rerun A with YOUR task FOV and tolerance before choosing.")
    return lines


def main() -> None:
    print(__doc__.split("\n\n")[0])
    lenses = [run("benign"), run("demanding")]
    cost = cost_and_weight()
    section("HOW TO READ THE WHOLE TABLE")
    for line in summary_lines(lenses, cost):
        indent = " " * (len(line) - len(line.lstrip(" -")))
        print("\n".join(textwrap.wrap(line, 90, subsequent_indent=indent + "  ")))


if __name__ == "__main__":
    main()
