"""The imonet command."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from imonet.cube import CALIFORNIA, HELD_OUT, TEST, VALIDATION, Cube
from imonet.evaluate import DENSITIES, RESULTS, THIN_SEEDS, Setup, density_name, report, run
from imonet.ngl import REGIONS, STEPS, WORKERS, read_steps
from imonet.train import TrainConfig

SPLITS = {"validation": VALIDATION, "test": TEST}
METHODS = ["zero", "idw", "idw+noise", "krige", "krige+noise", "gp", "diffusion", "regress", "regress+noise"]


def _density(s: str) -> float | None:
    return None if s == "full" else float(s.removesuffix("km"))


def _fetch(a) -> None:
    from imonet import ngl
    say = lambda line: print(line, flush=True)
    if a.what == "borders":
        from imonet import borders
        path = ngl.download(borders.URL, borders.BORDERS, refresh=a.refresh)
        say(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")
        return
    if a.what == "cfm":
        say(f"fault model extracted to {ngl.fetch_cfm(refresh=a.refresh)}")
        return
    if a.what == "rupture":
        from imonet import rupture
        if not a.file:
            raise SystemExit("fetch rupture: give --file, the simple_fault zip or GeoJSON downloaded from "
                             f"https://doi.org/{rupture.SOURCE['doi']}")
        path = rupture.install(a.file)
        traces = rupture.load(path)
        say(f"{path}: " + ", ".join(f"M{m:g} {len(p)} points" for m, p in sorted(traces.items(), reverse=True)))
        return
    if a.what == "meta":
        for path in ngl.fetch_metadata(refresh=a.refresh):
            say(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")
        return
    if bool(a.region) == bool(a.stations):
        raise SystemExit("fetch series: give --region or --stations")
    holdings = ngl.read_holdings()
    if a.region in ngl.STATIONS_OF:
        raise SystemExit(f"fetch series: {a.region} uses the stations of {ngl.STATIONS_OF[a.region]}")
    sel = ngl.select(holdings, REGIONS[a.region]) if a.region else holdings[holdings.sta.isin(a.stations)]
    say(f"fetching {len(sel)} stations with {a.workers} workers into {ngl.TENV3}/")
    results = ngl.fetch_series(sel.sta.tolist(), refresh=a.refresh, workers=a.workers, progress=say)
    failed = [r for r in results if r.error]
    if a.region:
        ngl.MANIFESTS.mkdir(parents=True, exist_ok=True)
        path = ngl.MANIFESTS / f"{a.region}.csv"
        ngl.manifest(sel, results).to_csv(path, index=False)
        say(f"manifest {path}")
    say(f"{len(results) - len(failed)} fetched, {len(failed)} failed" + (f": {[r.station for r in failed]}" if failed else ""))


def _build(a) -> None:
    from imonet import build, ngl
    say = lambda line: print(line, flush=True)
    manifest = ngl.MANIFESTS / f"{ngl.STATIONS_OF.get(a.region, a.region)}.csv"
    man = pd.read_csv(manifest)
    man = man[man.ok].reset_index(drop=True)
    say(f"building {a.region} from {len(man)} fetched stations")
    from imonet import borders
    countries = None
    if borders.BORDERS.exists():
        polygons = borders.load()
        countries = lambda lat, lon: borders.countries(lat, lon, polygons)
    else:
        say(f"no {borders.BORDERS} (imonet fetch borders): countries left empty")
    cube, summary = build.build_cube(man, lambda sta: ngl.read_tenv3(ngl.TENV3 / f"{sta}.tenv3"),
                                     read_steps(a.steps_file), build.REGION_CONFIG[a.region],
                                     pd.Timestamp(a.end) if a.end else None, progress=say, countries=countries)
    out = a.out or Path("data/cube") / f"{a.region}.npz"
    cube.save(out)
    summary["manifest"] = str(manifest)
    import sys
    summary["provenance"] = build.provenance(
        sys.argv, [manifest, Path(a.steps_file)], [ngl.TENV3 / f"{sta}.tenv3" for sta in man.sta], out)
    build.write_summary(summary, out.with_suffix(".json"))
    say(f"{out}: {summary['stations_kept']} stations, {summary['days']} days "
        f"({summary['first_day']} to {summary['last_day']}), coverage {summary['coverage']}")


def _c2st(a) -> None:
    import json
    from dataclasses import replace
    from imonet import c2st
    say = lambda line: print(line, flush=True)
    setup = Setup(Cube.load(a.cube), read_steps(a.steps_file))
    label = a.label or a.method
    for d in map(_density, a.density):
        base = a.results / c2st.folder(a.split) / label / density_name(d)
        cached = base / "windows.npz"
        if cached.exists():
            with np.load(cached) as z:
                w = {k: z[k] for k in z.files}
            w, dropped = c2st.filter_windows(w, setup)      # scoring rules may have changed since
            if dropped:
                say(f"{label} {density_name(d)}: {dropped} cached stations no longer scored, left out")
        else:
            say(f"{label} {density_name(d)}: generating windows")
            w = c2st.make_windows(setup, a.method, d, 0, a.results, a.model, a.target_noise, progress=say,
                                  split=SPLITS[a.split])
            base.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cached, **w)
        say(f"{label} {density_name(d)}: {len(w['t0'])} windows of {len(set(w['station']))} stations")
        for variant, clf in [(v, c) for v in a.variant for c in a.classifier]:
            summary, ex = c2st.run(w, variant, replace(c2st.TrainConfig(), classifier=clf), log=say)
            out = base / variant / clf
            out.mkdir(parents=True, exist_ok=True)
            summary = {"method": label, "kind": a.method, "density": density_name(d), **summary}
            (out / "summary.json").write_text(json.dumps(summary, indent=1))
            ex.to_csv(out / "examples.csv", index=False)
            say(f"{label} {density_name(d)} {variant} {clf}: accuracy {summary['accuracy']:.3f} "
                f"[{summary['ci_low']:.3f}, {summary['ci_high']:.3f}], p = {summary['p_value']:.2g}, "
                f"{summary['test_examples']} test examples; paired {summary['paired_accuracy']:.3f}, "
                f"p = {summary['paired_p_value']:.2g}, {summary['windows']} windows")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="imonet", description="Virtual GNSS stations from their neighbours.")
    p.add_argument("--cube", type=Path, default=CALIFORNIA)
    p.add_argument("--steps-file", type=Path, default=STEPS, help="NGL steps.txt")
    p.add_argument("--results", type=Path, default=RESULTS)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval", help="experiment A: generate held-out stations and score them")
    e.add_argument("method", choices=METHODS)
    e.add_argument("--split", choices=list(SPLITS), default="validation")
    e.add_argument("--density", nargs="+", default=[density_name(d) for d in DENSITIES],
                   help="full, or median nearest-neighbour spacing in km (default: full 25 60 100)")
    e.add_argument("--seeds", type=int, default=THIN_SEEDS, help="thinning seeds per thinned density")
    e.add_argument("--samples", type=int, default=32)
    e.add_argument("--model", type=Path, help="trained model directory (diffusion, regress, regress+noise)")
    e.add_argument("--label", help="name of the results (default: the method)")
    e.add_argument("--sampler-steps", type=int, default=32)
    e.add_argument("--guidance", type=float, default=1.0)
    e.add_argument("--target-noise", choices=["unknown", "given"], default="unknown",
                   help="diffusion, gp: withhold or pass the held-out station's training-years noise level")
    e.add_argument("--screen", action="store_true",
                   help="also score the samples screened for outliers as the cube was, as <label>-screened")

    t = sub.add_parser("train", help="train the diffusion model or regress")
    t.add_argument("kind", choices=["diffusion", "regress"])
    t.add_argument("--name", required=True, help="model directory under runs/models/")
    t.add_argument("--steps", type=int, default=TrainConfig.steps)
    t.add_argument("--batch", type=int, default=TrainConfig.batch)
    t.add_argument("--lr", type=float, default=TrainConfig.lr)
    t.add_argument("--log-every", type=int, default=TrainConfig.log_every)
    t.add_argument("--val-every", type=int, default=TrainConfig.val_every)
    t.add_argument("--workers", type=int, default=TrainConfig.workers)
    t.add_argument("--seed", type=int, default=TrainConfig.seed)
    t.add_argument("--station-noise", action="store_true",
                   help="condition on the target station's noise level (optional input, see model/net.py)")
    t.add_argument("--noise-drop", type=float, default=TrainConfig.noise_drop,
                   help="share of training samples with the noise level hidden")
    t.add_argument("--transients", type=float, default=TrainConfig.transient_p, metavar="P",
                   help="share of training samples drawn with a synthetic transient (docs/00-design.md §4.3)")

    b = sub.add_parser("eval-b", help="experiment B: planted fault-slip events")
    b.add_argument("method", choices=["zero", "idw", "idw+noise", "krige", "krige+noise", "gp", "diffusion", "regress"])
    b.add_argument("--split", choices=list(SPLITS), default="validation")
    b.add_argument("--density", nargs="+", default=[density_name(d) for d in DENSITIES])
    b.add_argument("--seeds", type=int, default=2, help="thinning seeds per thinned density")
    b.add_argument("--samples", type=int, default=16)
    b.add_argument("--model", type=Path)
    b.add_argument("--label")
    b.add_argument("--target-noise", choices=["unknown", "given"], default="unknown")
    b.add_argument("--per-template", type=int, default=30, help="events per template")
    b.add_argument("--ridgecrest", action="store_true", help="the real 2019 Ridgecrest events instead")
    b.add_argument("--skip-done", action="store_true", help="skip networks that already have results")

    sj = sub.add_parser("eval-stitch", help="P3: stitch generated windows into continuous series "
                                             "(blend and continuation; validation years)")
    sj.add_argument("--model", type=Path, required=True, help="a trained diffusion model")
    sj.add_argument("--density", nargs="+", default=["full", "60"])
    sj.add_argument("--seed", type=int, default=0, help="thinning seed")
    sj.add_argument("--samples", type=int, default=16)
    sj.add_argument("--label", default="diffusion-v3-unknown")
    sj.add_argument("--c2st-label", default="diffusion-v3-unknown",
                    help="classifier-test run whose windows and results are the unstitched reference")

    st = sub.add_parser("eval-steps", help="P2: coseismic steps planted at amplitudes from 1 cm to 3 m "
                                            "(validation years; does the response depend on the size?)")
    st.add_argument("method", choices=METHODS)
    st.add_argument("--density", nargs="+", default=["full", "60"])
    st.add_argument("--seed", type=int, default=0, help="thinning seed")
    st.add_argument("--samples", type=int, default=16)
    st.add_argument("--model", type=Path)
    st.add_argument("--label")
    st.add_argument("--target-noise", choices=["unknown", "given"], default="unknown")
    st.add_argument("--events", type=int, default=40)
    st.add_argument("--amplitudes", type=float, nargs="+", help="metres (default 0.01 0.03 0.1 0.3 1 3)")
    st.add_argument("--remove-steps", action="store_true",
                    help="remove each event's step from the neighbours and add back a kriged offset (P2 fallback)")
    st.add_argument("--plan-only", action="store_true", help="plan and save the events, run nothing")
    st.add_argument("--verdict", action="store_true",
                    help="apply the P2 decision rule to stored results of --label (against the GP), run nothing")

    ps = sub.add_parser("eval-postseismic", help="step removal with postseismic motion after the planted step "
                                                 "(validation years; the check before the freeze)")
    ps.add_argument("method", choices=METHODS)
    ps.add_argument("--density", nargs="+", default=["full", "60"])
    ps.add_argument("--seed", type=int, default=0, help="thinning seed")
    ps.add_argument("--samples", type=int, default=16)
    ps.add_argument("--model", type=Path)
    ps.add_argument("--label", help="name of the results (default: the method, +step-removal unless --no-remove-steps)")
    ps.add_argument("--target-noise", choices=["unknown", "given"], default="unknown")
    ps.add_argument("--events", type=int, default=40, help="the amplitude scan's planned events (runs/P2)")
    ps.add_argument("--no-remove-steps", action="store_true", help="run the method without step removal")
    ps.add_argument("--verdict", action="store_true", help="apply the rule to stored results of --label, run nothing")

    cp = sub.add_parser("compare", help="paired comparison of two methods, station by station")
    cp.add_argument("a")
    cp.add_argument("b")
    cp.add_argument("--score", nargs="+", default=["crps_fast", "energy_total"])
    cp.add_argument("--density", nargs="+", default=[density_name(d) for d in DENSITIES])
    cp.add_argument("--split", choices=list(SPLITS), default="validation")

    rs = sub.add_parser("rescore", help="recompute run summaries from their per-station scores")
    rs.add_argument("--split", choices=list(SPLITS), default="validation")
    rs.add_argument("--experiment", choices=["A", "B", "C2ST"], default="A",
                    help="A: runs/A summaries; B: planted events and Ridgecrest (runs/B); "
                         "C2ST: p-values of the classifier tests from their stored predictions")

    r = sub.add_parser("report", help="print the experiment A table")
    r.add_argument("--split", choices=list(SPLITS), default="validation")

    ex = sub.add_parser("export", help="plain data for drawing into runs/export/: the network and its thinnings, "
                                       "example windows, nearest recording stations of experiment C")
    ex.add_argument("--only", nargs="+", choices=["network", "examples", "distances"],
                    default=["network", "examples", "distances"])

    fe = sub.add_parser("fetch", help="download data into data/ (meta: NGL station table and steps; "
                                       "series: daily .tenv3 of a region's stations; cfm: SCEC fault model; "
                                       "borders: Natural Earth country polygons; rupture: the Kahramanmaraş "
                                       "fault traces, from a file downloaded by hand)")
    fe.add_argument("what", choices=["meta", "series", "cfm", "borders", "rupture"])
    fe.add_argument("--file", type=Path, help="for rupture: the downloaded simple_fault zip or GeoJSON")
    fe.add_argument("--region", choices=list(REGIONS), help="for series: the region's stations")
    fe.add_argument("--stations", nargs="+", help="for series: these station ids instead of a region")
    fe.add_argument("--workers", type=int, default=WORKERS, help="parallel downloads (NGL is a university server)")
    fe.add_argument("--refresh", action="store_true", help="download again even if cached")

    c = sub.add_parser("eval-c", help="experiment C: every Türkiye station from the others")
    c.add_argument("method", choices=METHODS)
    c.add_argument("--period", nargs="+", choices=["main", "sparse", "infit"], default=["main"])
    c.add_argument("--samples", type=int, default=32)
    c.add_argument("--model", type=Path, help="trained model directory (diffusion, regress, regress+noise)")
    c.add_argument("--label", help="name of the results (default: the method)")
    c.add_argument("--target-noise", choices=["unknown", "given"], default="unknown")
    c.add_argument("--screen", action="store_true", help="also score the samples screened for outliers")

    ca = sub.add_parser("eval-case", help="P4: the Kahramanmaraş case study, run once after the freeze "
                                          "(docs/00-design.md §6.6)")
    ca.add_argument("method", nargs="?", choices=METHODS)
    ca.add_argument("--parts", nargs="+", choices=["offsets", "postseismic", "year", "noise"],
                    help="default: all; the year after (Part 3) for diffusion without --remove-steps only")
    ca.add_argument("--samples", type=int, default=16)
    ca.add_argument("--model", type=Path, help="trained model directory (diffusion, regress, regress+noise)")
    ca.add_argument("--label", help="name of the results (default: the method, +step-removal with --remove-steps)")
    ca.add_argument("--target-noise", choices=["unknown", "given"], default="unknown")
    ca.add_argument("--remove-steps", action="store_true",
                    help="wrap the method in step removal, with the mainshock day as the step day")
    ca.add_argument("--rehearsal", action="store_true",
                    help="run the same code on the 2019 Ridgecrest earthquakes instead (held-out stations within "
                         "300 km, on --cube); results in runs/P4-rehearsal, which may be overwritten")
    ca.add_argument("--compare", nargs=2, metavar=("A", "B"),
                    help="instead of a run: paired comparison of the offset errors of two finished runs")

    cs = sub.add_parser("c2st", help="classifier two-sample test of generated against real stations")
    cs.add_argument("method", choices=METHODS)
    cs.add_argument("--density", nargs="+", default=["full", "60"])
    cs.add_argument("--variant", nargs="+", choices=["marginal", "conditional"], default=["marginal", "conditional"])
    cs.add_argument("--model", type=Path, help="trained model directory (diffusion, regress, regress+noise)")
    cs.add_argument("--label", help="name of the results (default: the method)")
    cs.add_argument("--target-noise", choices=["unknown", "given"], default="unknown")
    cs.add_argument("--classifier", nargs="+", choices=["features", "cnn"], default=["features", "cnn"])
    cs.add_argument("--split", choices=list(SPLITS), default="validation",
                    help="the days the windows are taken from; test results go to runs/C2ST-test")

    cw = sub.add_parser("check-windows", help="near-zero days and component correlations of the classifier "
                                                "test's stored windows, real against generated (read-only)")
    cw.add_argument("labels", nargs="+", help="results under runs/C2ST, e.g. diffusion-v3-unknown gp")
    cw.add_argument("--compare", nargs=2, metavar=("A", "B"),
                    help="also the feature classifier's accuracy against B minus A on the same windows")

    bu = sub.add_parser("build", help="build a region's data cube from the fetched series")
    bu.add_argument("--region", choices=list(REGIONS), required=True)
    bu.add_argument("--out", type=Path, help="default data/cube/<region>.npz")
    bu.add_argument("--end", help="last day of the cube (default: the latest epoch)")

    a = p.parse_args(argv)
    if a.cmd == "build":
        _build(a)
        return
    if a.cmd == "c2st":
        _c2st(a)
        return
    if a.cmd == "check-windows":
        from imonet import window_checks as W
        out = a.results / "C2ST" / "checks"
        setup = Setup(Cube.load(a.cube), read_steps(a.steps_file))
        scored = {str(s) for s, k in zip(setup.cube.sta, setup.keep) if k}
        gaps, corrs = W.check(a.results, a.labels, scored, log=lambda line: print(line, flush=True))
        if gaps.empty:
            raise SystemExit("check-windows: no stored windows for these labels")
        pd.set_option("display.width", 200)
        print(W.write(gaps, out / "near_zero.csv"))
        print(W.write(corrs, out / "correlations.csv"))
        print(gaps[gaps.eps == 0.1].groupby("method")[["windows", "real_day", "gen_day", "real_run", "gen_run"]]
              .mean().to_string(float_format=lambda v: f"{v:.4f}"))
        print(corrs.groupby(["part", "pair", "method"])[["real_median", "gen_median"]].mean()
              .unstack("method").round(2).to_string())
        if a.compare:
            cmp = W.compare_accuracy(a.results, *a.compare)
            print(W.write(cmp, out / f"accuracy_{a.compare[1]}_vs_{a.compare[0]}.csv"))
            print(cmp.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
        return
    if a.cmd == "eval-c":
        from imonet import experiment_c as C
        say = lambda line: print(line, flush=True)
        steps = read_steps(a.steps_file)
        for period in a.period:
            setup, windows = C.setup_for(period, steps, a.results)
            say(f"{period}: {setup.cube.n_sta} stations, {len(windows)} windows, "
                f"{int(setup.keep.sum())} scorable after QC and fallback fits")
            for s_ in C.run(setup, windows, period, a.method, a.samples, a.results, a.model, a.label,
                            screen=a.screen, target_noise=a.target_noise, progress=say):
                say(f"{s_['method']} {period}: nrmse_fast {s_['nrmse_fast']:.3f} crps_fast {s_['crps_fast']:.3f} "
                    f"({s_['scored_stations']} stations; Türkiye {s_['turkiye'].get('crps_fast', float('nan')):.3f}, "
                    f"{s_['scored_stations_turkiye']} stations; {s_['seconds']} s)")
        return
    if a.cmd == "fetch":
        _fetch(a)
        return
    if a.cmd == "eval-case":
        from imonet import case_study
        say = lambda line: print(line, flush=True)
        case = case_study.RIDGECREST if a.rehearsal else case_study.KAHRAMANMARAS
        if a.compare:
            r = case_study.compare(a.compare[0], a.compare[1], a.results, case=case)
            say(f"{r['a']} against {r['b']}, horizontal offset error over {r['stations']} stations: "
                f"{r['a_value']:.1f} against {r['b_value']:.1f} mm, difference {r['difference']:+.1f} "
                f"[{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]; {r['a']} better at {r['a_better_stations']} of "
                f"{r['compared_stations']}, sign test p = {r['sign_p']:.2g}")
            return
        if not a.method:
            raise SystemExit("eval-case: give a method, or --compare A B")
        case_study.run(read_steps(a.steps_file), a.method, a.label, tuple(a.parts) if a.parts else None,
                       a.samples, a.results,
                       model_dir=a.model, target_noise=a.target_noise, remove_steps=a.remove_steps, progress=say,
                       case=case, cube_path=a.cube if a.rehearsal else None)
        return
    if a.cmd == "report":
        with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 3):
            print(report(a.split, a.results))
        return
    if a.cmd == "eval-b":
        from imonet import experiment_b as B
        setup = Setup(Cube.load(a.cube), read_steps(a.steps_file))
        say = lambda line: print(line, flush=True)
        events = None if a.ridgecrest else B.load_or_plan(setup.cube, setup, SPLITS[a.split], a.split,
                                                          a.per_template, a.results, say)
        for d in map(_density, a.density):
            for seed in ([0] if d is None else range(a.seeds)):
                if a.ridgecrest:
                    df = B.ridgecrest(setup, a.method, d, seed, a.samples, a.results, a.model, a.label, a.target_noise)
                    big = df[df.observed_h_mm >= 5.0]
                    say(f"ridgecrest {density_name(d)} s{seed}: {len(df)} targets within 300 km, {len(big)} with "
                        f"offsets >= 5 mm: recovered {big.recovered_h.median():.2f} (median), error "
                        f"{big.error_h_mm.median():.1f} mm, 90% inside {big.inside90_h.mean():.2f}")
                    continue
                done = a.results / "B" / (a.label or a.method) / a.split / f"{density_name(d)}_s{seed}" / "summary.json"
                if a.skip_done and done.exists():
                    say(f"{a.label or a.method} {density_name(d)} s{seed}: done already, skipped")
                    continue
                df = B.run(setup, a.method, SPLITS[a.split], a.split, d, seed, events, a.samples, a.results,
                           a.model, a.label, a.target_noise, progress=say)
                seen = df[df.role == "seen"] if len(df) else df
                say(f"{a.label or a.method} {density_name(d)} s{seed}: rho {seen.rho.median():.3f} (median of "
                    f"{len(seen)} target-events)")
        return
    if a.cmd == "eval-stitch":
        from imonet import stitching
        from imonet.model.methods import DiffusionMethod
        say = lambda line: print(line, flush=True)
        setup = Setup(Cube.load(a.cube), read_steps(a.steps_file))
        method = DiffusionMethod(a.model, a.samples, target_noise="unknown")
        if not np.allclose(method.scale, setup.scale, rtol=1e-4):
            raise ValueError("the model was trained with a different component scale")
        for d in map(_density, a.density):
            seed = 0 if d is None else a.seed
            say(f"=== {a.label} {density_name(d)} s{seed}")
            stitching.run(setup, method, d, seed, a.label, a.c2st_label, a.results, progress=say)
        return
    if a.cmd == "eval-postseismic":
        import json
        import sys
        from imonet import experiment_postseismic as PS
        from imonet import experiment_steps as P2
        say = lambda line: print(line, flush=True)
        label = a.label or (a.method + ("" if a.no_remove_steps else "+step-removal"))
        if a.verdict:
            pd.set_option("display.width", 200)
            for d in map(_density, a.density):
                v = PS.verdict(a.results, label, density=density_name(d), seed=0 if d is None else a.seed)
                say(f"{label} {density_name(d)}: {'PASS' if v['pass'].all() else 'FAIL'}")
                say(v.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
            return
        setup = Setup(Cube.load(a.cube), read_steps(a.steps_file))
        events = P2.load_or_plan(setup.cube, setup, VALIDATION, "validation", a.events, a.results, say)
        for d in map(_density, a.density):
            seed = 0 if d is None else a.seed
            say(f"{label} {density_name(d)} s{seed}: {len(events)} events, amplitudes {PS.AMPLITUDES_M} m, "
                f"{len(PS.CASES)} cases")
            PS.run(setup, a.method, d, seed, events, n_samples=a.samples, root=a.results, model_dir=a.model,
                   label=label, target_noise=a.target_noise, remove_steps=not a.no_remove_steps, argv=sys.argv,
                   cube_path=a.cube, progress=say)
            summary = json.loads((a.results / PS.FOLDER / label / f"{density_name(d)}_s{seed}" / "summary.json").read_text())
            for case, e in summary["step_estimate"].items():
                say(f"  step estimate, {case}: {e['est_ratio_h_median']:.3f} of the planted step "
                    f"[{e['est_ratio_h_q05']:.3f}, {e['est_ratio_h_q95']:.3f}], {e['stations']} stations")
            for amp, cases in summary["by_amplitude"].items():
                for case, r in cases.items():
                    post = ", ".join(f"day {k.split('_')[2]} {v:.2f}" for k, v in r.items()
                                     if k.startswith("post_rho_") and k.endswith("_median"))
                    say(f"  {amp} m {case}: rho_h {r['rho_h_median']:.3f} ({r['seen']} seen), noise log2 "
                        f"{r['noise_log2_median']:+.3f}" + (f"; postseismic passed on: {post}" if post else ""))
        return
    if a.cmd == "eval-steps":
        from imonet import experiment_steps as P2
        say = lambda line: print(line, flush=True)
        if a.verdict:
            pd.set_option("display.width", 200)
            for d in map(_density, a.density):
                v = P2.verdict(a.results, a.label or a.method, density=density_name(d), seed=0 if d is None else a.seed)
                say(f"{a.label or a.method} {density_name(d)}: {'PASS' if v['pass'].all() else 'FAIL'}")
                say(v.to_string(float_format=lambda x: f"{x:.3f}"))
            return
        setup = Setup(Cube.load(a.cube), read_steps(a.steps_file))
        events = P2.load_or_plan(setup.cube, setup, VALIDATION, "validation", a.events, a.results, say)
        if a.plan_only:
            return
        amps = tuple(a.amplitudes) if a.amplitudes else P2.AMPLITUDES_M
        for d in map(_density, a.density):
            seed = 0 if d is None else a.seed
            df = P2.run(setup, a.method, d, seed, events, amps, a.samples, a.results, a.model, a.label,
                        a.target_noise, remove_steps=a.remove_steps, progress=say)
            for amp, s in P2.summarise(df).items() if len(df) else []:
                say(f"{a.label or a.method} {density_name(d)} s{seed} {amp} m: rho_h {s['rho_h_median']:.3f} "
                    f"({s['seen']} seen), noise log2 {s['noise_log2_median']:+.3f}, leak {s['leak_median']}")
        return
    if a.cmd == "compare":
        from imonet.significance import compare
        for d in a.density:
            for score in a.score:
                try:
                    r = compare(a.a, a.b, score, a.split, d, a.results)
                except (FileNotFoundError, ValueError) as err:
                    print(f"{d}: {err}")
                    continue
                print(f"{d:5s} {score:13s} {r['a']} {r['a_value']:.4f} vs {r['b']} {r['b_value']:.4f}: "
                      f"{r['difference']:+.4f} ({100 * r['relative']:+.1f}%), 95% CI [{r['ci_low']:+.4f}, "
                      f"{r['ci_high']:+.4f}]; {r['a']} better at {r['a_better_stations']}/{r['compared_stations']} "
                      f"stations, sign test p = {r['sign_p']:.2g} ({r['seeds']} networks)")
        return
    if a.cmd == "rescore":
        if a.experiment == "C2ST":
            from imonet.c2st import retest
            print(f"recomputed the p-values of {retest(a.results)} classifier tests")
            return
        if a.experiment == "B":
            from imonet.experiment_b import rescore as rescore_b
            print(f"rescored {rescore_b(Cube.load(a.cube), a.split, a.results)} runs of experiment B")
            return
        from imonet.evaluate import rescore
        print(f"rescored {rescore(Cube.load(a.cube), a.split, a.results)} runs")
        return
    if a.cmd == "export":
        from imonet.export import export
        made = export(a.cube, a.results, only=tuple(a.only), progress=lambda line: print(line, flush=True))
        if not any(made.values()):
            raise SystemExit("export: nothing written (inputs missing)")
        return

    if a.cmd == "train":
        from imonet.train import train
        from dataclasses import replace
        from imonet.model.net import NetConfig
        cfg = TrainConfig(kind=a.kind, steps=a.steps, batch=a.batch, lr=a.lr, log_every=a.log_every, val_every=a.val_every,
                          workers=a.workers, seed=a.seed, noise_drop=a.noise_drop, transient_p=a.transients,
                          net=replace(NetConfig(), station_noise=a.station_noise))
        root = a.results / "models"
        log_path = root / a.name / "train.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        def log(msg: str) -> None:
            print(msg, flush=True)
            with open(log_path, "a") as fh:
                fh.write(msg + "\n")
        train(a.name, cfg, Cube.load(a.cube), root, log)
        return

    setup = Setup(Cube.load(a.cube), read_steps(a.steps_file))
    held = set(setup.cube.sta[setup.cube.stations(HELD_OUT)].astype(str))
    n_held = int(setup.qc_dropped.sta.isin(held).sum()) if len(setup.qc_dropped) else 0
    print(f"scoring QC drops {len(setup.qc_dropped)} stations of the cube ({n_held} held out); "
          f"{setup.fallback_left_out} fallback-fit stations left out")
    for d in map(_density, a.density):
        for seed in ([0] if d is None else range(a.seeds)):
            for s in run(setup, a.method, SPLITS[a.split], a.split, d, seed, a.samples, a.results, a.model,
                         a.label, a.sampler_steps, a.guidance, a.screen, a.target_noise,
                         progress=lambda line: print(line, flush=True)):
                print(f"{s['method']} {s['density']} s{seed}: nrmse_fast {s.get('nrmse_fast', float('nan')):.3f} "
                      f"crps_fast {s.get('crps_fast', float('nan')):.3f} ({s['stations']} stations, "
                      f"{s['seconds']} s)", flush=True)
