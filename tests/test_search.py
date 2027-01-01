import numpy as np
import pytest

from frb_hough import Config, analyze_frb, search_spectrum
from frb_hough.utils import KDM_HZ, DM_to_k, k_to_DM, dedisperse_dynamic_spectrum


def injected_spectrum():
    freqs = np.linspace(1.2e9, 1.7e9, 96)
    times = np.arange(0, 1, .002)
    dm, top = 300., .2
    arrival = top + KDM_HZ * dm * (freqs**-2 - freqs[-1]**-2)
    dyn = np.random.default_rng(4).normal(size=(len(freqs), len(times)))
    dyn += 8 * np.exp(-.5 * ((times[None, :] - arrival[:, None]) / .003)**2)
    return dyn, times, freqs, dm, top


@pytest.mark.parametrize("statistic", ["peaks", "intensity"])
def test_blind_spectrum_injection(statistic):
    dyn, times, freqs, dm, top = injected_spectrum()
    result = search_spectrum(
        dyn, times / 86400, freqs, Config(dm_min=150, dm_max=600, statistic=statistic),
        epoch_mjd=.4 / 86400)
    best = result["cand"][:, 0]
    recovered_top = 86400 * best[8] + (freqs[-1]**-2 - best[0]) / (2 * best[3])
    assert k_to_DM(best[3]) == pytest.approx(dm, rel=.03)
    assert recovered_top == pytest.approx(top, abs=.008)
    assert best[5] > 8
    np.testing.assert_allclose(k_to_DM(result["hm_job"]["gridk"])[[0, -1]], [600, 150])


def test_intensity_sum_matches_direct_histogram():
    dyn, times, freqs, _, _ = injected_spectrum()
    result = search_spectrum(dyn, times/86400, freqs,
                             Config(dm_min=250, dm_max=350, statistic="intensity"),
                             epoch_mjd=.4/86400)
    job = result["hm_job"]
    ik = len(job["gridk"]) // 2
    x0 = freqs[:, None]**-2 - 2 * job["gridk"][ik] * (times[None, :] - .4)
    edges = np.r_[job["gridx"], job["gridx"][-1] + job["dx"][-1]]
    # Discard last edge, as upstream GFH uses half-open bins.
    valid = (x0 >= edges[0]) & (x0 < edges[-1])
    expected, _ = np.histogram(x0[valid], edges, weights=result["cr_tf"][valid])
    counts, _ = np.histogram(x0[valid], edges)
    np.testing.assert_allclose(result["hmap"][ik], expected, atol=1e-9)
    np.testing.assert_array_equal(result["occupancy"][ik], counts)
    good = counts > 0
    np.testing.assert_allclose(result["CR"][ik, good], expected[good]/np.sqrt(counts[good]), atol=1e-9)


def test_peak_noise_uses_only_eligible_frequencies():
    dyn, times, freqs, _, _ = injected_spectrum()
    result = search_spectrum(dyn, times/86400, freqs, Config(dm_min=250, dm_max=350),
                             epoch_mjd=.4/86400)
    j = result["hm_job"]
    ik = len(j["gridk"]) // 2
    x0 = freqs[1:-1, None]**-2 - 2*j["gridk"][ik]*(times[None, :] - .4)
    edges = np.r_[j["gridx"], j["gridx"][-1]+j["dx"][-1]]
    valid = (x0 >= edges[0]) & (x0 < edges[-1])
    p = np.broadcast_to(result["p0emp"], x0.shape)
    expected, _ = np.histogram(x0[valid], edges, weights=p[valid])
    np.testing.assert_allclose(result["MU"][:, ik], expected, atol=1e-9)


@pytest.mark.parametrize("statistic", ["peaks", "intensity"])
def test_targeted_pipeline_loaded_data(statistic):
    dyn, times, freqs, dm, top = injected_spectrum()
    start = 58000.
    paper_time = top + KDM_HZ*dm*((1712e6)**-2-freqs[-1]**-2)
    config = Config(dm_min=150, dm_max=600, tfft_mode="native",
                    epoch_fraction=.4, window_before_s=.25, window_after_s=.8,
                    statistic=statistic)
    result, diag = analyze_frb("synthetic.fil", top, start+paper_time/86400, dm,
                               config, True, loaded=(freqs/1e6, dyn.T,
                               {"tstart": start, "tsamp": times[1]-times[0]}))
    assert result["found"]
    assert result["recovered_dm"] == pytest.approx(dm, rel=.04)
    assert abs(result["tref_residual_ms"]) < 10
    assert diag["cand"].shape[0] == 17


def test_dm_and_unsupported_exponent():
    np.testing.assert_allclose(k_to_DM(DM_to_k([100., 300.])), [100., 300.])
    with pytest.raises(ValueError, match="Only n=3"):
        Config(n=3.1)


def test_dedispersion_shift_larger_than_observation():
    dyn = np.ones((2, 3))
    ts, _, _ = dedisperse_dynamic_spectrum(dyn, np.arange(3)*.001,
                                           np.array([1000., 1700.]), 1000., .001)
    np.testing.assert_allclose(ts, 1)


def test_invalid_cells_not_selected():
    data = np.random.default_rng(1).normal(size=(8, 50))
    result = search_spectrum(data, np.arange(50)*.002/86400,
                             np.linspace(1.2e9, 1.7e9, 8),
                             Config(dm_min=200, dm_max=400, threshold=100))
    assert not np.isfinite(result["CR"]).any()
    assert result["cand"].shape == (17, 0)
