"""Reproduces the tables of the manuscript "Firmware-Level MPPT Efficiency, Electricity
Subsidies and Distributed Solar Economics in Algeria" from the input files in ../data.

Version 1.1.0 (revision after peer review):
- the primary case credits DWT-P&O with the measured energy channel only: both technologies
  share the same inverter and battery replacement schedules;
- component-lifetime credits are reported separately as an upside sensitivity, with and
  without an end-of-horizon correction (replacement in year 24 net of residual value);
- a Monte Carlo sub-case restricts the efficiency gap to the certified-inverter range;
- national scaling reports undiscounted and discounted values and a 0.5 pp row.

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


def cash_model(Y, eta, d, I0, om_base, inv_cost, inv_yrs, bat_cost=0.0, bat_yrs=(), r=R, P=0.14, salvage=0.0):
    """Year-1 energy, 25-year energy, LCOE, NPV, IRR, DPP, BCR.
    inv_yrs and bat_yrs are replacement years; salvage is a residual value credited in year N."""
    t = np.arange(1, N + 1)
    E = KWP * Y * eta * (1 - d) ** (t - 1)
    C = np.full(N, om_base, dtype=float)
    for y in inv_yrs:
        C[y - 1] += inv_cost
    for y in bat_yrs:
        C[y - 1] += bat_cost
    C[N - 1] -= salvage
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


def case(a, tech, life_credit=False, **kw):
    """Primary case: DWT-P&O keeps the P&O replacement schedule (energy channel only)."""
    dwt = tech == "DWT-P&O"
    inv = int(a.inverter_year_dwt if (dwt and life_credit) else a.inverter_year_po)
    bat = years(a.battery_years_dwt if (dwt and life_credit) else a.battery_years_po)
    return cash_model(a.pre_mppt_yield_kwh_kwp_yr, a.eta_dwt if dwt else a.eta_po, a.degradation_pct_yr / 100,
                      a.capex_base_usd + (a.incremental_capex_usd if dwt else 0), a.om_pct_capex / 100 * a.capex_base_usd,
                      a.inverter_cost_usd, (inv,), a.battery_cost_usd, bat, **kw)


pd.DataFrame([dict(archetype=a.archetype, eta_po=round(a.eta_po, 6), eta_dwt=round(a.eta_dwt, 6)) for _, a in arch.iterrows()]
             ).to_csv(OUT / "composite_efficiencies.csv", index=False)

# Table 3 (primary case)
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

# Table 4 (primary case)
rows = []
for r in (0.04, 0.06, 0.08, 0.10, 0.12):
    for _, a in arch.iterrows():
        P = a.benchmark_price_usd_kwh
        po, dw = case(a, "P&O", r=r, P=P), case(a, "DWT-P&O", r=r, P=P)
        rows.append(dict(discount_rate=r, archetype=a.archetype, lcoe_po=round(po[2], 4), lcoe_dwt=round(dw[2], 4),
                         lcoe_change_pct=round((dw[2] / po[2] - 1) * 100, 2), dpp_po=round(po[5], 2), dpp_dwt=round(dw[5], 2)))
pd.DataFrame(rows).to_csv(OUT / "table4_discount_rate_sensitivity.csv", index=False)

# One-way sensitivity (El-Oued on-grid, DWT-P&O, cost-reflective)
on = arch.iloc[0]
def on_dwt(Y=on.pre_mppt_yield_kwh_kwp_yr, eta=on.eta_dwt, d=on.degradation_pct_yr / 100, capm=1.0, r=R):
    return cash_model(Y, eta, d, on.capex_base_usd * capm + 65, on.om_pct_capex / 100 * on.capex_base_usd, on.inverter_cost_usd, (12,), r=r)[2]
pd.DataFrame([dict(input="CAPEX -20% / +20%", low=on_dwt(capm=.8), high=on_dwt(capm=1.2)),
              dict(input="discount rate 6% / 10%", low=on_dwt(r=.06), high=on_dwt(r=.10)),
              dict(input="MPPT efficiency 97.67% / 93.52%", low=on_dwt(eta=.9767), high=on_dwt(eta=.9352)),
              dict(input="degradation 0.50 / 1.00 %/yr", low=on_dwt(d=.005), high=on_dwt(d=.01))]
             ).assign(base=on_dwt()).round(4).to_csv(OUT / "table_oneway_sensitivity.csv", index=False)

# Monte Carlo (primary case: no component-lifetime credit)
def monte_carlo(mode, seed):
    """mode: 'independent' (two efficiency draws), 'gap' (Tri(0,1.5,5.64) pp), 'certified' (U(0,0.5) pp)."""
    rng = np.random.default_rng(seed)
    out = []
    for _, a in arch.iterrows():
        P, offg = a.benchmark_price_usd_kwh, a.battery_cost_usd > 0
        d0, om = a.degradation_pct_yr / 100, a.om_pct_capex / 100 * a.capex_base_usd
        bp = years(a.battery_years_po)
        for i in range(int(gp.mc_draws)):
            r = rng.triangular(.06, .08, .11); cm = rng.triangular(.85, 1, 1.2); d = rng.triangular(.7 * d0, d0, 1.4 * d0)
            I = a.capex_base_usd * cm
            if mode == "independent":
                e_po = rng.triangular(.85, a.eta_po, .94); e_dw = rng.triangular(.935, a.eta_dwt, .977); gap = e_dw - e_po
            else:
                e_po = rng.triangular(.85, .90, .94)
                gap = rng.triangular(0, .015, .0564) if mode == "gap" else rng.uniform(0, .005)
                e_dw = min(e_po + gap, .99)
            po = cash_model(a.pre_mppt_yield_kwh_kwp_yr, e_po, d, I, om, a.inverter_cost_usd, (12,), a.battery_cost_usd, bp, r=r, P=P)
            dw = cash_model(a.pre_mppt_yield_kwh_kwp_yr, e_dw, d, I + a.incremental_capex_usd, om, a.inverter_cost_usd, (12,),
                            a.battery_cost_usd, bp, r=r, P=P)
            out.append(dict(archetype=a.archetype, draw=i + 1, gap_pp=gap * 100, lcoe_po=po[2], lcoe_dwt=dw[2],
                            lcoe_change_pct=(dw[2] / po[2] - 1) * 100, npv_gain_usd=dw[3] - po[3]))
    return pd.DataFrame(out)

for name, mode in (("table5_montecarlo_independent", "independent"), ("table5b_montecarlo_gap", "gap"),
                   ("table5c_montecarlo_certified", "certified")):
    mc = monte_carlo(mode, int(gp.mc_seed))
    mc.to_csv(OUT / f"{name}_draws.csv", index=False)
    s = mc.groupby("archetype", sort=False).agg(
        mean_lcoe_po=("lcoe_po", "mean"), mean_lcoe_dwt=("lcoe_dwt", "mean"),
        mean_lcoe_change_pct=("lcoe_change_pct", "mean"),
        p5_lcoe_change=("lcoe_change_pct", lambda x: x.quantile(.05)),
        p95_lcoe_change=("lcoe_change_pct", lambda x: x.quantile(.95)),
        mean_npv_gain=("npv_gain_usd", "mean"), median_npv_gain=("npv_gain_usd", "median"),
        p5_npv_gain=("npv_gain_usd", lambda x: x.quantile(.05)),
        p95_npv_gain=("npv_gain_usd", lambda x: x.quantile(.95)),
        share_npv_gain_positive=("npv_gain_usd", lambda x: (x > 0).mean()),
        mean_gap_pp=("gap_pp", "mean")).round(4)
    s.to_csv(OUT / f"{name}_summary.csv")

# properties of the Tri(0, 1.5, 5.64) gap distribution
a_, c_, b_ = 0.0, 1.5, 5.64
cdf = lambda x: (x - a_) ** 2 / ((b_ - a_) * (c_ - a_)) if x <= c_ else 1 - (b_ - x) ** 2 / ((b_ - a_) * (b_ - c_))
pd.DataFrame([dict(mean=(a_ + b_ + c_) / 3, share_below_0p26=cdf(.26), share_below_0p5=cdf(.5), share_below_mode=cdf(1.5))]
             ).round(4).to_csv(OUT / "gap_distribution_properties.csv", index=False)

# Table 6: national scaling (undiscounted and discounted at r)
nat_d = gp.national_degradation
t = np.arange(1, N + 1)
deg = ((1 - nat_d) ** (t - 1)).sum()
pv = ((1 - nat_d) ** (t - 1) * (1 + R) ** -t).sum()
rows = []
for mw, gap in ((500, .0564), (3000, .005), (3000, .025), (3000, .0564), (15000, .005), (15000, .025), (15000, .0564)):
    gwh = mw * 1000 * gp.national_yield * gap / 1e6
    gas = gwh * gp.gas_per_kwh
    rows.append(dict(capacity_mw=mw, gain_pp=round(gap * 100, 2), energy_gwh_yr=round(gwh, 1), gas_mm3_yr=round(gas, 1),
                     gas_bcm_25yr=round(gas * deg / 1000, 2), co2_kt_yr=round(gwh * gp.emission_factor, 1),
                     co2_mt_25yr=round(gwh * gp.emission_factor * deg / 1000, 2), export_value_musd_yr=round(gas * gp.gas_netback, 1),
                     export_value_musd_25yr_undiscounted=round(gas * gp.gas_netback * deg),
                     export_value_musd_pv=round(gas * gp.gas_netback * pv)))
pd.DataFrame(rows).to_csv(OUT / "table6_national_scaling.csv", index=False)

# Table 7: efficiency transfer (El-Oued, energy channel only) and break-even gap by incremental cost
off = arch.iloc[2]
on_po, off_po = case(on, "P&O"), case(off, "P&O", P=gp.price_diesel)
def gain(a, gap, extra, P, base):
    return cash_model(a.pre_mppt_yield_kwh_kwp_yr, a.eta_po + gap, a.degradation_pct_yr / 100, a.capex_base_usd + extra,
                      a.om_pct_capex / 100 * a.capex_base_usd, a.inverter_cost_usd, (12,), a.battery_cost_usd,
                      years(a.battery_years_po), P=P)
rows = []
for gap in np.round(np.arange(0, 0.0601, 0.001), 4):
    o, f = gain(on, gap, 65, .14, on_po), gain(off, gap, 65, gp.price_diesel, off_po)
    rows.append(dict(gap_pp=round(gap * 100, 1), ongrid_lcoe=round(o[2], 4), ongrid_npv_gain=round(o[3] - on_po[3]),
                     offgrid_lcoe=round(f[2], 4), offgrid_npv_gain=round(f[3] - off_po[3])))
pd.DataFrame(rows).to_csv(OUT / "table7_efficiency_transfer.csv", index=False)
be = []
for extra in (65, 130, 200):
    gg = np.linspace(0, .02, 2001)
    gon = np.array([gain(on, g, extra, .14, on_po)[3] - on_po[3] for g in gg])
    goff = np.array([gain(off, g, extra, gp.price_diesel, off_po)[3] - off_po[3] for g in gg])
    be.append(dict(incremental_cost_usd=extra, breakeven_gap_ongrid_pp=round(gg[np.argmax(gon >= 0)] * 100, 2),
                   breakeven_gap_offgrid_pp=round(gg[np.argmax(goff >= 0)] * 100, 2)))
pd.DataFrame(be).to_csv(OUT / "table7b_breakeven_gap_by_cost.csv", index=False)

# Table 8: off-grid decomposition (diesel price)
om_off = off.om_pct_capex / 100 * off.capex_base_usd
Pd = gp.price_diesel
def off_npv(eta, extra, inv_yrs, bat_yrs, salvage=0.0):
    return cash_model(off.pre_mppt_yield_kwh_kwp_yr, eta, off.degradation_pct_yr / 100, off.capex_base_usd + extra, om_off,
                      off.inverter_cost_usd, inv_yrs, off.battery_cost_usd, bat_yrs, P=Pd, salvage=salvage)
po_ref = off_npv(off.eta_po, 0, (12,), (5, 10, 15, 20))
gross_energy = off_npv(off.eta_dwt, 0, (12,), (5, 10, 15, 20))
primary = off_npv(off.eta_dwt, 65, (12,), (5, 10, 15, 20))
upside = off_npv(off.eta_dwt, 65, (13,), (6, 12, 18))
# end-of-horizon correction: replacement in year 24 and residual values in year 25 for both technologies
inv_c, bat_c = off.inverter_cost_usd, off.battery_cost_usd
po_corr = off_npv(off.eta_po, 0, (12, 24), (5, 10, 15, 20), salvage=inv_c * 11 / 12)
dw_corr_primary = off_npv(off.eta_dwt, 65, (12, 24), (5, 10, 15, 20), salvage=inv_c * 11 / 12)
dw_corr_upside = off_npv(off.eta_dwt, 65, (13,), (6, 12, 18, 24), salvage=inv_c * 1 / 13 + bat_c * 5 / 6)
rows = [dict(item="P&O reference", lcoe=po_ref[2], npv=po_ref[3]),
        dict(item="gross energy gain (before USD 65)", lcoe=gross_energy[2], npv=gross_energy[3]),
        dict(item="DWT-P&O primary case (energy channel, after USD 65)", lcoe=primary[2], npv=primary[3]),
        dict(item="DWT-P&O with lifetime credit (upside, as originally modelled)", lcoe=upside[2], npv=upside[3]),
        dict(item="P&O reference, horizon-corrected", lcoe=po_corr[2], npv=po_corr[3]),
        dict(item="DWT-P&O primary, horizon-corrected", lcoe=dw_corr_primary[2], npv=dw_corr_primary[3]),
        dict(item="DWT-P&O with lifetime credit, horizon-corrected", lcoe=dw_corr_upside[2], npv=dw_corr_upside[3])]
t8 = pd.DataFrame(rows)
t8["npv_gain_vs_matching_po"] = [0, gross_energy[3] - po_ref[3], primary[3] - po_ref[3], upside[3] - po_ref[3],
                                 0, dw_corr_primary[3] - po_corr[3], dw_corr_upside[3] - po_corr[3]]
t8.round(4).to_csv(OUT / "table8_offgrid_decomposition.csv", index=False)

for f in ("table3_financial_performance", "table5b_montecarlo_gap_summary", "table5c_montecarlo_certified_summary",
          "table6_national_scaling", "table7b_breakeven_gap_by_cost", "table8_offgrid_decomposition",
          "table_oneway_sensitivity", "gap_distribution_properties", "composite_efficiencies"):
    print(f); print(pd.read_csv(OUT / f"{f}.csv").to_string(index=False)); print()
