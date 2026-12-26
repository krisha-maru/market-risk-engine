import numpy as np, pandas as pd, pytest
from scipy import stats
from src import (var_historical as vh, var_parametric as vp, var_montecarlo as vm,
                 expected_shortfall as es, attribution as at, volatility as vol,
                 backtest as bt, portfolio as pf, stress as st)

K = 4
rng = np.random.default_rng(0)
A = rng.normal(size=(K, K))
COV = (A @ A.T) * 1e-4 / K + np.eye(K) * 1e-4
W = np.array([.4, .3, .2, .1])
SIGMA = np.sqrt(W @ COV @ W)


@pytest.fixture(scope="module")
def sim():
    X = np.random.default_rng(1).multivariate_normal(np.zeros(K), COV, 500_000)
    return X


@pytest.mark.parametrize("alpha", [0.95, 0.99])
def test_three_var_methods_converge(sim, alpha):
    exact = stats.norm.ppf(alpha) * SIGMA
    assert vh.hist_var(pd.Series(sim @ W), alpha) == pytest.approx(exact, rel=0.03)
    assert vp.parametric_var(W, COV, alpha) == pytest.approx(exact, rel=1e-12)
    assert vm.mc_var_es(W, COV, alpha, n=500_000)[0] == pytest.approx(exact, rel=0.02)


def test_es_normal_matches_simulation(sim):
    a = 0.975
    exact = SIGMA * stats.norm.pdf(stats.norm.ppf(a)) / (1 - a)
    assert vp.parametric_es(W, COV, a) == pytest.approx(exact)
    assert es.es_from_losses(-(sim @ W), a) == pytest.approx(exact, rel=0.03)


def test_es_geq_var(sim):
    for a in (.9, .95, .99):
        assert vh.hist_es(pd.Series(sim @ W), a) >= vh.hist_var(pd.Series(sim @ W), a)
        assert vp.parametric_es(W, COV, a, dist="t") >= vp.parametric_var(W, COV, a, dist="t")


def test_t_var_has_same_variance_scaling():
    assert vp.parametric_var(W, COV, .99, 10) == pytest.approx(vp.parametric_var(W, COV, .99, 1) * np.sqrt(10))


def test_euler_allocation_sums_to_total():
    idx = list("abcd")
    out = at.parametric_attribution(pd.Series(W, idx), pd.DataFrame(COV, idx, idx), .99, 1e8)
    assert out["component_VaR"].sum() == pytest.approx(vp.parametric_var(W, COV, .99, 1, 1e8))
    assert out["pct_contribution"].sum() == pytest.approx(1)


def test_historical_es_attribution_sums_to_es():
    R = pd.DataFrame(np.random.default_rng(3).multivariate_normal(np.zeros(K), COV, 5000), columns=list("abcd"))
    out = at.historical_es_attribution(R, pd.Series(W, list("abcd")), .99, 1.0)
    assert out["component_ES"].sum() == pytest.approx(vh.hist_es(R @ W, .99))


def test_ewma_recursion_by_hand():
    r = np.array([.01, -.02, .015, .005, -.01] * 10)
    s2 = vol.ewma_variance_series(r, .94, init_n=30).values
    manual = np.var(r[:30], ddof=1)
    for t in range(1, 5):
        manual = .94 * manual + .06 * r[t - 1] ** 2
        assert s2[t] == pytest.approx(manual)


def test_ewma_cov_diag_matches_variance_series():
    X = np.random.default_rng(5).normal(0, .01, (200, 3))
    C = vol.ewma_cov_series(X, .94)
    for i in range(3):
        v = vol.ewma_variance_series(X[:, i], .94).values
        assert C[:200, i, i] == pytest.approx(v)


def test_psd():
    assert vol.is_psd(COV)
    bad = np.array([[1, 2], [2, 1.]])
    assert not vol.is_psd(bad) and vol.is_psd(vol.nearest_psd(bad))


def test_kupiec_known_values():
    # 250 days, 99%: exactly expected count -> LR small, not rejected
    e = np.zeros(250); e[[10, 100]] = 1
    lr, p = bt.kupiec_pof(e, .99)
    assert p > .05
    # 15 exceptions in 250 -> reject
    e2 = np.zeros(250); e2[:15] = 1
    assert bt.kupiec_pof(e2, .99)[1] < .01
    # zero exceptions must not produce NaN
    assert np.isfinite(bt.kupiec_pof(np.zeros(250), .99)[0])


def test_christoffersen_detects_clustering():
    e = np.zeros(500); e[200:210] = 1               # one cluster of 10
    assert bt.christoffersen_independence(e)[1] < .01
    e2 = np.zeros(500); e2[::50] = 1                # evenly spread
    assert bt.christoffersen_independence(e2)[1] > .05


def test_basel_zone():
    e = np.zeros(300); e[-3:] = 1
    assert bt.basel_zone(e) == "green"
    e[-7:] = 1; assert bt.basel_zone(e) == "yellow"
    e[-12:] = 1; assert bt.basel_zone(e) == "red"


def test_backtest_no_lookahead_and_coverage():
    X = pd.DataFrame(np.random.default_rng(9).multivariate_normal(np.zeros(K), COV, 2500), columns=list("abcd"))
    res = bt.rolling_var_forecasts(X, W, .99, "parametric", window=500)
    assert abs(res["exception"].mean() - .01) < .006   # well specified model => ~1%
    # changing day t's return must not change day t's VaR
    X2 = X.copy(); X2.iloc[1000] *= 10
    res2 = bt.rolling_var_forecasts(X2, W, .99, "parametric", window=500)
    assert res.loc[X.index[1000], "var"] == pytest.approx(res2.loc[X.index[1000], "var"], rel=1e-12)


def test_portfolio_matches_loop_and_validates():
    R = pd.DataFrame(np.random.default_rng(2).normal(0, .01, (50, K)), columns=list("abcd"))
    p = pf.Portfolio(R, pd.Series(W, list("abcd")), 100.)
    loop = [sum(W[j] * R.iloc[i, j] for j in range(K)) for i in range(50)]
    assert np.allclose(p.port_returns.values, loop)
    with pytest.raises(ValueError):
        pf.Portfolio(R, pd.Series([.5, .3, .1, .2], list("abcd")))


def test_bond_shock_sign_and_convexity():
    assert st.bond_price_change(8, 90, .02) == pytest.approx(-.16 + .018)


def test_repair_reverting_glitch_and_split():
    from src import data_loader as dl
    idx = pd.bdate_range("2019-01-01", periods=60)
    base = pd.Series(100 * np.cumprod(1 + np.random.default_rng(4).normal(0, .005, 60)), idx)
    g = base.copy(); g.iloc[30:32] = g.iloc[30:32] / 100          # 2-day glitch, then back
    rep, act = dl.repair_glitches(pd.DataFrame({"x": g}))
    full, aligned, _ = dl.clean_prices(pd.DataFrame({"x": g}))
    assert aligned["x"].pct_change().abs().max() < .05 and act
    sp = base.copy(); sp.iloc[:30] = sp.iloc[:30] * 10             # unadjusted 1:10 split
    rep2, act2 = dl.repair_glitches(pd.DataFrame({"x": sp}))
    assert rep2["x"].pct_change().abs().max() < .05 and "split" in act2[0]
