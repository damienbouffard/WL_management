"""One page per lake: quality of the level forecast (routing with perfect inflow, 2024-2026) against persistence of the last level.
Page: settings (outflow correction decay rho, shrinkage alpha towards persistence), table of the RMSE at 1 to 5 days for routing and persistence, the 3-day-ahead level hindcast
against the observed level (2024-2026), and the error against lead time. Output documents/lake_sheets.pdf (use --force to overwrite) and data/Level2/forecast/lake_sheet_scores.csv.
The skill is the one of src/forecast_lakes.py (same rule, same settings from lake_rho.csv); the real forecast also carries the error of the inflow forecast, which is not in this test.
Run: python src/lake_sheets.py [--force]"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast_lakes as F  # noqa: E402
import hybrid_aare as H  # noqa: E402
import hybrid_basins as B  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

OUT = H.ROOT / "documents/lake_sheets.pdf"


def hindcast(c, rule, scale, lead=3, start="2024-01-01"):
    obs = rule["level"].dropna(); raw = sum(H.read_station(s, "Q").reindex(H.dates) for s in c["inflow"]) * scale
    xh = F.extra_hist(c) if c["lake"] in F.EXTRA else None
    if xh is not None:
        raw = raw + xh
    rows = []; stop = H.dates[-1] - pd.Timedelta(days=6)
    for t0 in obs.index[(obs.index >= start) & (obs.index <= stop)]:
        days = pd.date_range(t0 + pd.Timedelta(days=1), periods=5)
        if not all(d in obs.index for d in days) or raw.loc[days].isna().any() or raw.loc[t0 - pd.Timedelta(days=6):t0].isna().any():
            continue
        hist0 = raw.loc[t0 - pd.Timedelta(days=5):t0].to_numpy()
        lev, _ = F.route(rule, float(obs[t0]), days.dayofyear.to_numpy(), raw.loc[days].to_numpy(), hist0, F.out_resid(rule, c["lake"], t0, float(obs[t0]), list(hist0)))
        lev = obs[t0] + rule.get("alpha", 1.0) * (lev - obs[t0]); rows.append(dict(date=days[lead - 1], routed=lev[lead - 1], persistence=obs[t0], observed=obs[days[lead - 1]]))
    return pd.DataFrame(rows).set_index("date")


def main():
    if OUT.exists() and "--force" not in sys.argv:
        sys.exit(f"{OUT} exists; use --force to overwrite")
    run = sorted(p.stem[-10:] for p in (F.OUTD).glob("forecast_members_*.csv"))[-1]
    fst = set(pd.read_csv(F.OUTD / f"forecast_members_{run}.csv", dtype={"station": str}).station)
    items = []
    for name in ("reuss", "rhone"):
        c = B.setup(name); items.append((c, B.fit_rule(c)))
    for name in F.GENERIC:
        c = F.generic_config(name, fst); rule, _ = F.generic_rule(c); items.append((c, rule))
    sk = pd.read_csv(F.OUTD / "lake_skill.csv"); rows = []; LL = pd.read_csv(F.OUTD / "lake_learning_scores_noq.csv"); LL = LL[LL.period == "2024-2026"]   # learned level change (used in the forecast)
    with PdfPages(OUT) as pdf:
        for c, rule in items:
            lake = c["lake"]; ok = H.training_days(); raw = sum(H.read_station(s, "Q").reindex(H.dates) for s in c["inflow"])
            scale = 1.0 if lake in F.EXTRA else float(rule["proxy"][ok].mean() / raw[ok].mean())
            rule["rho"] = F.RHO_CACHE.get(lake, F.RHO_OUT); rule["alpha"] = F.ALPHA_CACHE.get(lake, 1.0)
            s = sk[sk.lake == lake].sort_values("lead")
            if s.empty:
                continue
            ln = LL[LL.lake == lake].sort_values("lead").set_index("lead").rmse_learned_level_m
            hc = hindcast(c, rule, scale); fig = plt.figure(figsize=(8.27, 11.69)); gs = fig.add_gridspec(4, 2, height_ratios=[0.6, 1.1, 1.6, 1.4], hspace=0.5, wspace=0.3)
            ax = fig.add_subplot(gs[0, :]); ax.axis("off")
            better = (s.rmse_routing_m < s.rmse_persistence_m).sum()
            ax.text(0, 0.95, lake, fontsize=18, weight="bold", va="top"); ax.text(0, 0.45, f"Lake area {c['area'] / 1e6:.1f} km2; inflow gauges {', '.join(map(str, c['inflow'])) or '-'}" + (f" plus the outflow of {F.EXTRA[lake][0]}" if lake in F.EXTRA else "") +
                    f"\nOutflow correction decay rho = {rule['rho']:.1f} per day; shrinkage of the routed change towards persistence alpha = {rule['alpha']:.2f}\nThe forecast uses the learned level change (LightGBM, trained on earlier years only, perfect inflow in this test): RMSE below persistence at {int((ln.reindex(s.lead).to_numpy() < s.rmse_persistence_m.to_numpy()).sum())} of 5 lead times; the fitted rule at {better} of 5", fontsize=9, va="top")
            ax = fig.add_subplot(gs[1, 0]); ax.axis("off"); tb = [[int(r.lead), f"{ln.get(r.lead, np.nan) * 100:.1f}", f"{r.rmse_routing_m * 100:.1f}", f"{r.rmse_persistence_m * 100:.1f}", f"{100 * (1 - ln.get(r.lead, np.nan) / r.rmse_persistence_m):+.0f} %"] for r in s.itertuples()]
            t = ax.table(cellText=tb, colLabels=["Lead (d)", "Learned (cm)", "Rule (cm)", "Persist. (cm)", "Learned gain"], loc="center", cellLoc="center"); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.4)
            ax = fig.add_subplot(gs[1, 1]); ax.plot(s.lead, ln.reindex(s.lead).to_numpy() * 100, "o-", color="#2e7d32", label="learned level change (forecast)"); ax.plot(s.lead, s.rmse_routing_m * 100, "o-", color="#1b6ca8", label="fitted rule routing"); ax.plot(s.lead, s.rmse_persistence_m * 100, "s--", color="#999", label="persistence")
            ax.set_xlabel("lead time (days)"); ax.set_ylabel("level RMSE (cm)"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25)
            ax = fig.add_subplot(gs[2, :]); ax.plot(hc.index, hc.observed, "k", lw=1, label="observed"); ax.plot(hc.index, hc.routed, color="#c0392b", lw=0.9, label="routed, 3 days ahead"); ax.plot(hc.index, hc.persistence, color="#999", lw=0.8, ls="--", label="persistence (level 3 days earlier)")
            ax.set_ylabel("level (m)"); ax.legend(frameon=False, fontsize=8, ncol=3); ax.grid(alpha=0.25); ax.set_title("3-day-ahead level, fitted rule routing, 2024-2026", fontsize=9)
            ax = fig.add_subplot(gs[3, 0]); e1 = hc.routed - hc.observed; e2 = hc.persistence - hc.observed; bins = np.linspace(-0.3, 0.3, 41) if e2.abs().max() < 1 else 40
            ax.hist(e1.clip(-0.3, 0.3) * 100, bins=np.linspace(-30, 30, 41), histtype="step", color="#c0392b", label="routing"); ax.hist(e2.clip(-0.3, 0.3) * 100, bins=np.linspace(-30, 30, 41), histtype="step", color="#999", label="persistence")
            ax.set_xlabel("3-day error (cm, clipped at 30)"); ax.legend(frameon=False, fontsize=8)
            ax = fig.add_subplot(gs[3, 1]); mo = hc.groupby(hc.index.month); ax.plot(mo.apply(lambda x: np.sqrt(((x.routed - x.observed) ** 2).mean())) * 100, "o-", color="#c0392b", label="routing"); ax.plot(mo.apply(lambda x: np.sqrt(((x.persistence - x.observed) ** 2).mean())) * 100, "s--", color="#999", label="persistence")
            ax.set_xlabel("month"); ax.set_ylabel("3-day RMSE (cm)"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25)
            pdf.savefig(fig); plt.close(fig); rows.append(dict(lake=lake, rho=rule["rho"], alpha=rule["alpha"], beats_persistence_leads=int(better)))
    pd.DataFrame(rows).to_csv(F.OUTD / "lake_sheet_scores.csv", index=False); print("wrote", OUT, len(rows), "pages")


if __name__ == "__main__":
    main()
