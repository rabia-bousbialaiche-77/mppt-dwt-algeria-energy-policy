"""Reproduces the tables of the manuscript "Firmware-Level MPPT Efficiency, Electricity
Subsidies and Distributed Solar Economics in Algeria" from the input files in ../data.

Usage:  python code/model.py
Outputs: CSV files in ../results
Requires: Python 3.9+, numpy, pandas
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "results"
OUT.mkdir(exist_ok=True)

bench = pd.read_csv(DATA / "mppt_benchmarks.csv")
arch = pd.read_csv(DATA / "archetypes.csv")
gp = pd.read_csv(DATA / "global_parameters.csv").set_index("parameter")["value"].astype(float)
N, R, FX, KWP = int(gp.lifetime), gp.real_discount_rate, gp.exchange_rate, gp.system_size
PRICES = {"subsidized": gp.price_subsidized, "cost_reflective": gp.price_cost_reflective, "diesel": gp.price_diesel}


def years(s):
    return tuple(int(x) for x in str(s).split(";")) if isinstance(s, str) and s else ()


def cash_model(Y, eta, d, I0, om_base, inv_cost, inv_yr, bat_cost=0.0, bat_yrs=(), r=R, P=0.14):
    """Return year-1 energy, 25-year energy, LCOE, NPV, IRR, DPP and BCR."""
    t = np.arange(1, N + 1)
    E = KWP * Y * eta * (1 - d) ** (t - 1)
    C = np.full(N, om_base)
    C[inv_yr - 1] += inv_cost
    for b in bat_yrs:
        C[b - 1] += bat_cost
    df = (1 + r) ** -t
    lcoe = (I0 + (C * df).sum()) / (E * df).sum()
    cf = E * P - C
    npv = (cf * df).sum() - I0
    cum = np.cumsum(cf * df) - I0
    k = np.where(cum >= 0)[0]
    dpp = np.nan
    if len(k):
        k = k[0]
        prev = cum[k - 1] if k > 0 else -I0
        dpp = k + (-prev) / (cf[k] * df[k])
    irr = np.nan
    f = lambda x: (cf * (1 + x) ** -t).sum() - I0
    if f(-0.99) > 0 > f(1.0):
        lo, hi = -0.99, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        irr = (lo + hi) / 2
    bcr = (E * P * df).sum() / (I0 + (C * df).sum())
    return E[0], E.sum() / 1000, lcoe, npv, irr, dpp, bcr


# composite efficiencies (Table 1 means weighted by site)
st = bench[bench.regime == "static"][["po_efficiency_pct", "dwt_efficiency_pct"]].mean() / 100
dy = bench[bench.regime == "dynamic"][["po_efficiency_pct", "dwt_efficiency_pct"]].mean() / 100
arch["eta_po"] = arch.static_weight * st.iloc[0] + arch.dynamic_weight * dy.iloc[0]
arch["eta_dwt"] = arch.static_weight * st.iloc[1] + arch.dynamic_weight * dy.iloc[1]


def case(a, tech, **kw):
    dwt = tech == "DWT-P&O"
    return cash_model(a.pre_mppt_yield_kwh_kwp_yr, a.eta_dwt if dwt else a.eta_po, a.degradation_pct_yr / 100,
                      a.capex_base_usd + (a.incremental_capex_usd if dwt else 0), a.om_pct_capex / 100 * a.capex_base_usd,
                      a.inverter_cost_usd, int(a.inverter_year_dwt if dwt else a.inverter_year_po), a.battery_cost_usd,
                      years(a.battery_years_dwt if dwt else a.battery_years_po), **kw)


# Table 3
rows = []
for _, a in arch.iterrows():
    regimes = ["subsidized", "cost_reflective"] if "on-grid" in a.archetype else ["cost_reflective", "diesel"]
    for reg in regimes:
        base = None
        for tech in ("P&O", "DWT-P&O"):
            e1, e25, lc, npv, irr, dpp, bcr = case(a, tech, P=PRICES[reg])
            base = (lc, npv) if tech == "P&O" else base
            rows.append(dict(archetype=a.archetype, price_regime=reg, technology=tech, year1_kwh=round(e1),
                             yield_25yr_mwh=round(e25, 1), lcoe_usd_kwh=round(lc, 4), lcoe_dzd_kwh=round(lc * FX, 2),
                             lcoe_change_pct=None if tech == "P&O" else round((lc / base[0] - 1) * 100, 2),
                             npv_usd=round(npv), npv_gain_usd=None if tech == "P&O" else round(npv - base[1]),
                             irr_pct=None if np.isnan(irr) or npv < 0 else round(irr * 100, 2),
                             dpp_years=None if np.isnan(dpp) else round(dpp, 2), bcr=round(bcr, 3)))
pd.DataFrame(rows).to_csv(OUT / "table3_financial_performance.csv", index=False)

# Table 4
rows = []
for r in (0.04, 0.06, 0.08, 0.10, 0.12):
    for _, a in arch.iterrows():
        P = a.benchmark_price_usd_kwh
        po, dw = case(a, "P&O", r=r, P=P), case(a, "DWT-P&O", r=r, P=P)
        rows.append(dict(discount_rate=r, archetype=a.archetype, lcoe_po=round(po[2], 4), lcoe_dwt=round(dw[2], 4),
                         lcoe_change_pct=round((dw[2] / po[2] - 1) * 100, 2), dpp_po=round(po[5], 2), dpp_dwt=round(dw[5], 2)))
pd.DataFrame(rows).to_csv(OUT / "table4_discount_rate_sensitivity.csv", index=False)

# Monte Carlo: Table 5 (independent efficiency draws) and Table 5b (direct draw of the gap)
def monte_carlo(direct_gap, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _, a in arch.iterrows():
        P, offg = a.benchmark_price_usd_kwh, a.battery_cost_usd > 0
        d0, om = a.degradation_pct_yr / 100, a.om_pct_capex / 100 * a.capex_base_usd
        for i in range(int(gp.mc_draws)):
            r = rng.triangular(.06, .08, .11); cm = rng.triangular(.85, 1, 1.2); d = rng.triangular(.7 * d0, d0, 1.4 * d0)
            I = a.capex_base_usd * cm
            if direct_gap:
                e_po = rng.triangular(.85, .90, .94); e_dw = min(e_po + rng.triangular(0, .015, .0564), .99)
                life = offg and rng.random() < 0.5
            else:
                e_po = rng.triangular(.85, a.eta_po, .94); e_dw = rng.triangular(.935, a.eta_dwt, .977); life = True
            bp, bd = years(a.battery_years_po), (years(a.battery_years_dwt) if life else years(a.battery_years_po))
            po = cash_model(a.pre_mppt_yield_kwh_kwp_yr, e_po, d, I, om, a.inverter_cost_usd, int(a.inverter_year_po), a.battery_cost_usd, bp, r=r, P=P)
            dw = cash_model(a.pre_mppt_yield_kwh_kwp_yr, e_dw, d, I + a.incremental_capex_usd, om, a.inverter_cost_usd,
                            int(a.inverter_year_dwt if (life and not direct_gap) or (direct_gap and life) else a.inverter_year_po),
                            a.battery_cost_usd, bd, r=r, P=P)
            out.append(dict(archetype=a.archetype, draw=i + 1, lcoe_po=po[2], lcoe_dwt=dw[2],
                            lcoe_change_pct=(dw[2] / po[2] - 1) * 100, npv_gain_usd=dw[3] - po[3]))
    return pd.DataFrame(out)

for name, direct in (("table5_montecarlo_independent", False), ("table5b_montecarlo_gap", True)):
    mc = monte_carlo(direct, int(gp.mc_seed))
    mc.to_csv(OUT / f"{name}_draws.csv", index=False)
    s = mc.groupby("archetype").agg(mean_lcoe_po=("lcoe_po", "mean"), mean_lcoe_dwt=("lcoe_dwt", "mean"),
                                     mean_lcoe_change_pct=("lcoe_change_pct", "mean"),
                                     p5_lcoe_change=("lcoe_change_pct", lambda x: x.quantile(.05)),
                                     p95_lcoe_change=("lcoe_change_pct", lambda x: x.quantile(.95)),
                                     mean_npv_gain=("npv_gain_usd", "mean"),
                                     p5_npv_gain=("npv_gain_usd", lambda x: x.quantile(.05)),
                                     p95_npv_gain=("npv_gain_usd", lambda x: x.quantile(.95)),
                                     share_npv_gain_positive=("npv_gain_usd", lambda x: (x > 0).mean())).round(4)
    s.to_csv(OUT / f"{name}_summary.csv")

# Table 6: national scaling
rows = []
for mw, gap in ((500, .0564), (3000, .025), (3000, .0564), (15000, .025), (15000, .0564)):
    gwh = mw * 1000 * gp.national_yield * gap / 1e6
    deg = sum((1 - 0.0072) ** (t - 1) for t in range(1, N + 1))  # national average degradation factor
    rows.append(dict(capacity_mw=mw, gain_pp=gap * 100, energy_gwh_yr=round(gwh, 1), gas_mm3_yr=round(gwh * gp.gas_per_kwh, 1),
                     gas_bcm_25yr=round(gwh * gp.gas_per_kwh * deg / 1000, 2), co2_kt_yr=round(gwh * gp.emission_factor, 1),
                     co2_mt_25yr=round(gwh * gp.emission_factor * deg / 1000, 2), export_value_musd_yr=round(gwh * gp.gas_per_kwh * gp.gas_netback, 1),
                     export_value_musd_25yr=round(gwh * gp.gas_per_kwh * gp.gas_netback * deg)))
pd.DataFrame(rows).to_csv(OUT / "table6_national_scaling.csv", index=False)

# Table 7: efficiency transfer (El-Oued, energy channel only) and Table 8: off-grid decomposition
on, off = arch.iloc[0], arch.iloc[2]
on_po, off_po = case(on, "P&O"), case(off, "P&O", P=gp.price_diesel)
rows = []
for gap in np.round(np.arange(0, 0.0601, 0.001), 4):
    o = cash_model(on.pre_mppt_yield_kwh_kwp_yr, on.eta_po + gap, on.degradation_pct_yr / 100, on.capex_base_usd + 65,
                   on.om_pct_capex / 100 * on.capex_base_usd, on.inverter_cost_usd, 12)
    f = cash_model(off.pre_mppt_yield_kwh_kwp_yr, off.eta_po + gap, off.degradation_pct_yr / 100, off.capex_base_usd + 65,
                   off.om_pct_capex / 100 * off.capex_base_usd, off.inverter_cost_usd, 12, off.battery_cost_usd, (5, 10, 15, 20), P=gp.price_diesel)
    rows.append(dict(gap_pp=gap * 100, ongrid_lcoe=round(o[2], 4), ongrid_npv_gain=round(o[3] - on_po[3]),
                     offgrid_lcoe=round(f[2], 4), offgrid_npv_gain=round(f[3] - off_po[3])))
pd.DataFrame(rows).to_csv(OUT / "table7_efficiency_transfer.csv", index=False)

om_off = off.om_pct_capex / 100 * off.capex_base_usd
energy = cash_model(off.pre_mppt_yield_kwh_kwp_yr, off.eta_dwt, .0075, 17565, om_off, 2000, 12, 4500, (5, 10, 15, 20), P=gp.price_diesel)
life = cash_model(off.pre_mppt_yield_kwh_kwp_yr, off.eta_po, .0075, 17565, om_off, 2000, 13, 4500, (6, 12, 18), P=gp.price_diesel)
both = case(off, "DWT-P&O", P=gp.price_diesel)
pd.DataFrame([dict(case="P&O reference", lcoe=off_po[2], npv=off_po[3]), dict(case="energy channel only", lcoe=energy[2], npv=energy[3]),
              dict(case="lifetime channel only", lcoe=life[2], npv=life[3]), dict(case="both channels", lcoe=both[2], npv=both[3])]
             ).assign(npv_gain=lambda x: x.npv - off_po[3]).round(4).to_csv(OUT / "table8_offgrid_decomposition.csv", index=False)

print(pd.read_csv(OUT / "table3_financial_performance.csv").to_string(index=False))
print(pd.read_csv(OUT / "table5b_montecarlo_gap_summary.csv").to_string(index=False))
print(pd.read_csv(OUT / "table8_offgrid_decomposition.csv").to_string(index=False))
