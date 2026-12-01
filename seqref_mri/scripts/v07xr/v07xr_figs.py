# SEQREF-V07XRF v0.4 -- scripts.v07xr.v07xr_figs
# LIFETIME: KEEP
# =============================================================================
# Purpose: M8 of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): paper outputs
#   built only from saved rows and arrays (277 §3-§4).
#   * fit_panels   end-of-fit validation PNGs for one run: selected and
#                  final epoch (one panel if they coincide); residual arms
#                  show parent, refined, both error maps and |correction|;
#                  a parent-only selection shows the parent, labelled.
#                  Writes fit_panels.json (paths, case IDs, epochs).
#   * fig2         validation PSNR and NLL vs epoch (separate panels, thin
#                  line per seed, selected epochs marked).
#   * table1       zero-fill, four arms: PSNR, SSIM, NMSE, deltas, per-seed.
#   * fig3         sorted per-volume primary dPSNR + mean/CI per contrast.
#   * fig4         sealed test figure cases, figure-4 seed, common scales.
#   * fig5         cosine vs correction/parent-error ratio, coloured by the
#                  change in missing-coefficient squared error.
#   * main          CLI: `fit` (one run) and `paper` (all outputs).
#   Matplotlib 3.9.2 (host pin), Agg backend. Errors typed and logged; no
#   fallback or placeholder output. Undefined cosines are counted, not drawn.
#
# Changelog
#   v0.4 (2026-12-01): G1 follow-up (before the G6 seal) -- Table 1 reports
#     chain parameters and chain latency PER SEED (was: first seed's
#     parameters, seed-mean latency) and a per-seed selection column;
#     parent-only selections are marked "*" with a footnote.
#   v0.3 (2026-12-01): Table 1 training-time column states that it
#     includes validation and checkpoint I/O (M7 v0.3 timing source).
#   v0.2 (2026-12-01): fourth review -- end-of-fit panels share one error
#     scale per case across selected and final; Figure 5 counts undefined
#     cosines by recorded reason; Table 1 adds cost (chain parameters,
#     chain latency per case, epochs, training wall time) from
#     test_cost.json.
#   v0.1 (2026-12-01): initial M8 (end-of-fit panels, Table 1, Figures 2-5).
# =============================================================================
from __future__ import annotations

import collections
import argparse
import json
import logging
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa

from seqref_mri.scripts import v05lt_common as C  # noqa: E402
from seqref_mri.scripts.v07xr import v07xr_manifest as M1  # noqa: E402
from seqref_mri.scripts.v07xr import v07xr_train as TR  # noqa: E402

__abbr__ = "SEQREF-V07XRF"
__version__ = "0.4"
logger = logging.getLogger(__name__)

ARM_COLOR = {"nsf_alone": "#257de0", "rnvp_alone": "#f47230",
             "rnvp_on_nsf": "#00b894", "nsf_on_nsf": "#f2a600"}
ARM_LABEL = {"nsf_alone": "NSF", "rnvp_alone": "RealNVP",
             "rnvp_on_nsf": "NSF + RealNVP", "nsf_on_nsf": "NSF + NSF"}
DIVERGE = LinearSegmentedColormap.from_list(
    "v07xr_div", ["#257de0", "#d9d9d9", "#ec4647"])
DPI = 150


class V07XRFError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XRFError(code, message)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return C.sha256_file(path)


def _run(run_dir: Path) -> dict:
    """Ledger facts of a completed run (rows/panels by epoch)."""
    recs = C.Ledger(Path(run_dir) / "ledger.jsonl").records()
    ends = [r["body"] for r in recs if r["kind"] == "run_end"]
    require(len(ends) == 1 and ends[0]["status"] == "completed",
            "RUN_INCOMPLETE", str(run_dir))
    start = [r["body"] for r in recs if r["kind"] == "run_start"][0]
    commits = [r["body"] for r in recs if r["kind"] == C.COMMIT_KIND]
    last = commits[-1]["retained"]
    return {"dir": Path(run_dir), "end": ends[0],
            "cfg": start["identity"]["config"], "commits": commits,
            "retained": last}


def _artifact(run: dict, role: str):
    ent = run["retained"].get(role)
    require(ent is not None, "ARTIFACT_ROLE", f"{run['dir']}: {role}")
    p = run["dir"] / "store" / ent["name"]
    require(C.sha256_file(p) == ent["sha256"], "ARTIFACT_HASH", str(p))
    return p


def _val(run: dict, epoch: int) -> tuple:
    rows = json.loads(_artifact(run, f"val_e{epoch:03d}").read_bytes())
    pan = np.load(_artifact(run, f"panels_e{epoch:03d}"))
    return {r["rank"]: r for r in rows["rows"]}, pan


# ---------------------------------------------------------------------------
# End-of-fit validation panels (277 §3)
# ---------------------------------------------------------------------------
def fit_panels(run_dir: Path, split: dict, out: Path) -> dict:
    run = _run(run_dir)
    arm, seed = run["cfg"]["arm"], run["cfg"]["seed"]
    residual = TR.ARMS[arm][1] == "residual"
    sel = run["end"]["selected"]
    final = run["end"]["epochs"]
    parent_only = sel == TR.PARENT_ONLY
    roles = [("selected", 0 if parent_only else sel)]
    if final != roles[0][1] or parent_only:
        roles.append(("final", final))
    vid = {r["rank"]: r["volume_id"] for r in split["validation"]}
    data = {role: _val(run, ep) for role, ep in roles}
    ranks = sorted(int(k.split("_")[0][1:]) for k in
                   data[roles[0][0]][1].files if k.endswith("_reference"))
    out = Path(out)

    def _maps(role, r):
        """Display magnitudes and error maps of one case for one role."""
        _, pan = data[role]
        ref = np.abs(pan[f"r{r}_reference"])
        po = role == "selected" and parent_only
        rec = np.abs(pan[f"r{r}_parent" if po else f"r{r}_reconstruction"])
        m = {"ref": ref, "zf": np.abs(pan[f"r{r}_zero_filled"]), "rec": rec,
             "err_rec": np.abs(rec - ref)}
        if residual:
            par = np.abs(pan[f"r{r}_parent"])
            m.update(par=par, err_par=np.abs(par - ref),
                     corr=(np.zeros_like(par) if po
                           else np.abs(pan[f"r{r}_correction"])))
        return m
    emax = {r: max(float(v.max()) for role, _ in roles
                   for k, v in _maps(role, r).items()
                   if k.startswith("err") or k == "corr") for r in ranks}
    files = {}
    for role, ep in roles:
        rows, pan = data[role]
        show_parent = residual
        cols = (["reference", "zero-filled", "parent", "refined",
                 "|err| parent", "|err| refined", "|correction|"]
                if show_parent else
                ["reference", "zero-filled", "reconstruction", "|err|"])
        fig, axes = plt.subplots(len(ranks), len(cols),
                                 figsize=(2.0 * len(cols), 2.2 * len(ranks)),
                                 squeeze=False)
        for i, r in enumerate(ranks):
            m = _maps(role, r)
            vmax = float(m["ref"].max())
            imgs = ([m["ref"], m["zf"], m["par"], m["rec"], m["err_par"],
                     m["err_rec"], m["corr"]] if show_parent else
                    [m["ref"], m["zf"], m["rec"], m["err_rec"]])
            for j, (img, title) in enumerate(zip(imgs, cols)):
                ax = axes[i, j]
                is_err = title.startswith("|")
                ax.imshow(img, cmap="magma" if is_err else "gray", vmin=0.0,
                          vmax=emax[r] if is_err else vmax)
                ax.set_xticks([])
                ax.set_yticks([])
                if i == 0:
                    ax.set_title(title, fontsize=8)
            row = rows[r]
            lab = (f"{vid[r]}\nPSNR {row['psnr']:.2f} dB  "
                   f"SSIM {row['ssim']:.3f}")
            if residual:
                d = 0.0 if role == "selected" and parent_only \
                    else row["delta_psnr_vs_parent"]
                lab += f"\ndPSNR vs parent {d:+.3f} dB"
            axes[i, 0].set_ylabel(lab, fontsize=7)
        tag = ("parent-only fallback (zero correction)"
               if role == "selected" and parent_only else f"epoch {ep}")
        fig.suptitle(f"{ARM_LABEL[arm]}  seed {seed}  {role}: {tag}",
                     fontsize=9)
        name = f"{arm}_s{seed}_{role}.png"
        files[name] = {"sha256": _save(fig, out / name), "role": role,
                       "epoch": ep, "parent_only": role == "selected"
                       and parent_only}
    man = {"run_dir": str(run["dir"]), "arm": arm, "seed": seed,
           "case_ranks": ranks, "case_ids": [vid[r] for r in ranks],
           "error_scale_per_case": {str(r): emax[r] for r in ranks},
           "arrays": {role: str(_artifact(run, f"panels_e{ep:03d}"))
                      for role, ep in roles}, "files": files,
           "code": {"abbr": __abbr__, "version": __version__}}
    (out / f"{arm}_s{seed}_fit_panels.json").write_bytes(M1.canon(man))
    return man


# ---------------------------------------------------------------------------
# Figure 2: validation curves
# ---------------------------------------------------------------------------
def fig2(runs: dict, out: Path) -> str:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for arm, seeds in runs.items():
        for k, (s, d) in enumerate(sorted(seeds.items())):
            run = _run(Path(d))
            ep = [c["epoch"] for c in run["commits"]]
            ps = [c["summary"]["mean_psnr"] for c in run["commits"]]
            nl = [c["summary"]["mean_nll_per_dim"] for c in run["commits"]]
            col = ARM_COLOR[arm]
            lab = ARM_LABEL[arm] if k == 0 else None
            a1.plot(ep, ps, color=col, lw=1.0, marker=".", ms=4, label=lab)
            a2.plot(ep, nl, color=col, lw=1.0, marker=".", ms=4, label=lab)
            sel = run["end"]["selected"]
            if sel == TR.PARENT_ONLY:
                a1.plot([0], [run["end"]["psnr"]], marker="o", ms=8,
                        mfc="white", mec=col, ls="none")
            else:
                a1.plot([sel], [ps[ep.index(sel)]], marker="o", ms=8,
                        color=col, mec="white", ls="none")
    a1.set(xlabel="epoch", ylabel="validation PSNR (dB)",
           title="Validation PSNR (filled = selected; open = parent-only)")
    a2.set(xlabel="epoch", ylabel="validation NLL (nats / free real dim)",
           title="Validation NLL")
    for a in (a1, a2):
        a.grid(alpha=0.3, lw=0.5)
        a.legend(fontsize=7, frameon=False)
    return _save(fig, Path(out) / "figure2_validation_curves.png")


# ---------------------------------------------------------------------------
# Table 1, Figures 3-5 (sealed test outputs)
# ---------------------------------------------------------------------------
def _load_eval(eval_dir: Path) -> tuple:
    d = Path(eval_dir)
    doc = json.loads((d / "test_eval.json").read_bytes())
    got = {}
    for n, sha in doc["files"].items():
        require(C.sha256_file(d / n) == sha, "EVAL_FILE_HASH", n)
        got[n] = d / n
    rows = json.loads(got["test_rows.json"].read_bytes())["rows"]
    summ = json.loads(got["test_summary.json"].read_bytes())
    summ["cost"] = json.loads(got["test_cost.json"].read_bytes())
    return doc, rows, summ, np.load(got["test_panels.npz"])


def table1(summ: dict, out: Path) -> str:
    t = summ["table1"]
    seeds = [str(s) for s in summ["seeds"]]
    cost = summ["cost"]["runs"]
    hdr = (["method", "PSNR", "SSIM", "NMSE_u", "dPSNR vs parent",
            "dPSNR vs NSF"] + [f"PSNR s{s}" for s in seeds]
           + ["selected (per seed)", "params chain M (per seed)",
              "chain ms/case (per seed)", "epochs (per seed)",
              "train wall h (sum; incl. val + checkpoint I/O)"])
    lines = ["| " + " | ".join(hdr) + " |",
             "|" + "---|" * len(hdr)]
    zf = t["zero_fill"]
    lines.append("| zero-fill | " + f"{zf['psnr']:.3f} | {zf['ssim']:.4f}"
                 + " | n/a" * (len(hdr) - 3) + " |")

    def fmt(x, p):
        return "n/a" if x is None else f"{x:+.{p}f}"
    for arm in TR.ARMS:
        r = t[arm]
        nm = r["nmse_u"]
        cells = [ARM_LABEL[arm], f"{r['psnr']:.3f}", f"{r['ssim']:.4f}",
                 "n/a" if nm["mean"] is None else
                 f"{nm['mean']:.4g} (undef {nm['n_undefined']})",
                 fmt(r["delta_vs_parent_db"], 3),
                 fmt(r["delta_vs_nsf_db"], 3)]
        cells += [f"{r['per_seed_psnr'][s]:.3f}" for s in seeds]
        cr = [cost[arm][s] for s in seeds]
        walls = [c["train_wall_s"] for c in cr]

        def per_seed(fn):
            return " / ".join(
                f"s{s}: {fn(c)}{'*' if c['selected'] == TR.PARENT_ONLY else ''}"
                for s, c in zip(seeds, cr))
        cells += [per_seed(lambda c: "parent-only"
                           if c["selected"] == TR.PARENT_ONLY
                           else f"epoch {c['selected']}"),
                  per_seed(lambda c: f"{c['params_chain'] / 1e6:.1f}"),
                  per_seed(lambda c: f"{c['chain_ms_per_case']:.1f}"),
                  "/".join(str(c["epochs"]) for c in cr),
                  ("n/a" if None in walls else f"{sum(walls) / 3600:.3f}")]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("* parent-only selection: the deployed chain is the frozen "
                 "NSF parent (parameters = parent); its measured latency "
                 "includes the residual wrapper (parent evaluated twice).")
    lines.append(f"Cost: {summ['cost']['device']}, batch "
                 f"{summ['cost']['batch']}, threads "
                 f"{summ['cost']['cpu_threads']}; "
                 f"{summ['cost']['definition']}.")
    for k, c in summ["contrasts"].items():
        lines.append(f"- {k}: mean {c['mean_db']:+.4f} dB, 95% CI "
                     f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}], "
                     f"n={c['n_volumes']} volumes, {c['decision']}")
    p = Path(out) / "table1.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return C.sha256_file(p)


def fig3(summ: dict, out: Path) -> str:
    prim = summ["contrasts"][summ["primary"]]
    vals = np.sort(np.array(list(prim["per_volume_db"].values())))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6),
                                 gridspec_kw={"width_ratios": [2.2, 1]})
    a1.bar(np.arange(len(vals)), vals, width=0.8,
           color=ARM_COLOR["rnvp_on_nsf"])
    a1.axhline(0.0, color="#191919", lw=0.8)
    a1.set(xlabel="test volume (sorted)", ylabel="dPSNR (dB)",
           title="NSF + RealNVP minus NSF, per volume (seed mean)")
    names = list(summ["contrasts"])
    for i, k in enumerate(names):
        c = summ["contrasts"][k]
        arm = k.split("-")[0]
        a2.errorbar([i], [c["mean_db"]], yerr=[[c["mean_db"] - c["ci95"][0]],
                    [c["ci95"][1] - c["mean_db"]]], fmt="o", ms=8,
                    color=ARM_COLOR[arm], capsize=4)
    a2.axhline(0.0, color="#191919", lw=0.8)
    a2.axhline(0.10, color="#666666", lw=0.8, ls="--")
    a2.set_xticks(range(len(names)),
                  [ARM_LABEL[k.split("-")[0]] + "\nvs NSF" for k in names],
                  fontsize=7)
    a2.set(ylabel="mean dPSNR (dB), paired 95% CI",
           title="Planned contrasts (dashed: +0.10 dB)")
    for a in (a1, a2):
        a.grid(alpha=0.3, lw=0.5, axis="y")
    return _save(fig, Path(out) / "figure3_paired_dpsnr.png")


def fig4(doc: dict, panels, seal: dict, split: dict, out: Path) -> str:
    seed = seal["figures"]["figure4_seed"]
    vid = {i: t["volume_id"] for i, t in enumerate(split["test"])}
    ranks = sorted(doc["fig_ranks"])

    def g(arm, r, k):
        return panels[f"{arm}__s{seed}__r{r}__{k}"]
    cols = ["reference", "zero-filled", "NSF", "RealNVP", "NSF + RealNVP",
            "|err| NSF", "|err| RealNVP", "|err| refined", "|correction|"]
    fig, axes = plt.subplots(len(ranks), len(cols),
                             figsize=(1.9 * len(cols), 2.1 * len(ranks)),
                             squeeze=False)
    for i, r in enumerate(ranks):
        ref = np.abs(g("nsf_alone", r, "reference"))
        recs = [np.abs(g(a, r, "reconstruction"))
                for a in ("nsf_alone", "rnvp_alone", "rnvp_on_nsf")]
        errs = [np.abs(x - ref) for x in recs]
        corr = np.abs(g("rnvp_on_nsf", r, "correction"))
        emax = max(float(e.max()) for e in errs + [corr])
        imgs = [ref, np.abs(g("nsf_alone", r, "zero_filled"))] + recs \
            + errs + [corr]
        for j, (img, t) in enumerate(zip(imgs, cols)):
            ax = axes[i, j]
            is_err = t.startswith("|")
            ax.imshow(img, cmap="magma" if is_err else "gray", vmin=0.0,
                      vmax=emax if is_err else float(ref.max()))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(t, fontsize=8)
        axes[i, 0].set_ylabel(vid[r], fontsize=7)
    fig.suptitle(f"Sealed test figure cases, seed {seed} (common scales "
                 "per case)", fontsize=9)
    return _save(fig, Path(out) / "figure4_test_cases.png")


def fig5(rows: list, out: Path) -> str:
    arms = [a for a in TR.ARMS if TR.ARMS[a][1] == "residual"]
    fig, axes = plt.subplots(1, len(arms), figsize=(5 * len(arms), 3.8),
                             squeeze=False)
    for ax, arm in zip(axes[0], arms):
        rs = [r["refiner"] for r in rows if r["arm"] == arm]
        ok = [x for x in rs if x["cosine"] is not None]
        und = collections.Counter(x["cosine_undefined_reason"] for x in rs
                                  if x["cosine"] is None)
        if ok:
            x = np.array([o["correction_norm"] / o["parent_error_norm"]
                          for o in ok])
            y = np.array([o["cosine"] for o in ok])
            c = np.array([o["delta_sq_err"] for o in ok])
            lim = max(float(np.abs(c).max()), 1e-30)
            sc = ax.scatter(x, y, c=c, cmap=DIVERGE, s=24, edgecolors="white",
                            linewidths=0.5,
                            norm=TwoSlopeNorm(0.0, -lim, lim))
            fig.colorbar(sc, ax=ax, label="change in missing-coef sq. error")
        ax.axhline(0.0, color="#666666", lw=0.6)
        ax.set(xlabel="||c|| / ||parent residual||",
               ylabel="cosine(c, true residual)", ylim=(-1.05, 1.05),
               title=f"{ARM_LABEL[arm]}: {len(ok)} cases drawn; undefined: "
                     + (", ".join(f"{k} {v}" for k, v in sorted(und.items()))
                        or "none"))
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.3, lw=0.5)
    return _save(fig, Path(out) / "figure5_correction_behaviour.png")


def paper_outputs(seal_path: Path, seal_sha256: str, eval_dir: Path,
                  out: Path) -> dict:
    raw = Path(seal_path).read_bytes()
    require(M1.sha_bytes(raw) == seal_sha256, "SEAL_HASH", str(seal_path))
    seal = json.loads(raw)
    split = M1.load_split_manifest(Path(seal["split_manifest"]),
                                   seal["split_sha256"])
    doc, rows, summ, panels = _load_eval(eval_dir)
    require(doc["seal_sha256"] == seal_sha256, "EVAL_SEAL_MISMATCH", "")
    runs = {a: {s: f["run_dir"] for s, f in v.items()}
            for a, v in seal["runs"].items()}
    out = Path(out)
    res = {"figure2": fig2(runs, out), "table1": table1(summ, out),
           "figure3": fig3(summ, out),
           "figure4": fig4(doc, panels, seal, split, out),
           "figure5": fig5(rows, out), "fit_panels": {}}
    for a, v in runs.items():
        for s, d in v.items():
            res["fit_panels"][f"{a}/{s}"] = fit_panels(
                Path(d), split, out / "fit_panels")["files"]
    (out / "paper_outputs.json").write_bytes(M1.canon(
        {"seal_sha256": seal_sha256, "outputs": res,
         "code": {"abbr": __abbr__, "version": __version__}}))
    logger.info("[%s] paper outputs written to %s", __abbr__, out)
    return res


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__abbr__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fit", help="end-of-fit panels for one run")
    a.add_argument("--run-dir", required=True)
    a.add_argument("--split-manifest", required=True)
    a.add_argument("--split-sha256", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("paper", help="Table 1, Figures 2-5, fit panels")
    b.add_argument("--seal", required=True)
    b.add_argument("--seal-sha256", required=True)
    b.add_argument("--eval-dir", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "fit":
            split = M1.load_split_manifest(Path(args.split_manifest),
                                           args.split_sha256)
            fit_panels(Path(args.run_dir), split, Path(args.out))
        else:
            paper_outputs(Path(args.seal), args.seal_sha256,
                          Path(args.eval_dir), Path(args.out))
    except (V07XRFError, M1.V07XRMError, C.V05LTError) as exc:
        logger.error("[%s] refused: %s", __abbr__, exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
