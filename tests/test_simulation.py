import numpy as np
import pytest
from scipy.stats import gamma
from frb_hough.simulation import (choose_fft_grid, chirp_limited_tfft,
    simulate_noise, simulate_fft_noise, noise_properties)
from frb_hough.injections import Pulse, render_pulse, inject_pulse
from frb_hough.recovery import Config, recover, match_injection
from frb_hough.utils import KDM_HZ, abs_fdot


def fixture():
    grid = choose_fft_grid(1.399e9, 1.401e9, 280, .005)
    delay = KDM_HZ*300*(grid.freqs_hz[0]**-2-grid.freqs_hz[-1]**-2)
    return grid, Pulse(300, (grid.duration_s-delay)/2, 20e-6)


@pytest.mark.parametrize("n_avg", [1, 4])
def test_chirp_limit(n_avg):
    grid = choose_fft_grid(1.39e9, 1.41e9, 280, .01, n_avg=n_avg)
    assert grid.tfft_s <= chirp_limited_tfft(grid.freq_hi_hz, 280, n_avg)
    assert abs_fdot(grid.freq_hi_hz, 280)*grid.dt_s <= grid.df_hz
    assert (grid.nchan+1)/grid.bandwidth_hz > chirp_limited_tfft(grid.freq_hi_hz, 280, n_avg)


@pytest.mark.parametrize("generate", [simulate_noise, simulate_fft_noise])
def test_white_noise(generate):
    grid = choose_fft_grid(1.39e9, 1.41e9, 280, .01)
    a = generate(grid, seed=14)
    p = noise_properties(a, grid)
    assert abs(p["mean"]-1) < .025
    assert abs(p["variance"]-.5) < .035
    assert abs(p["frequency_correlation"]) < .03
    assert abs(p["time_correlation"]) < .03
    assert abs(p["peak_probability"]-p["expected_peak_probability"]) < .01


def test_reference_injection():
    g, p = fixture()
    a = simulate_noise(g, seed=5)
    template = render_pulse(g, p, backend="reference")
    np.testing.assert_allclose(template.sum(axis=1)*g.dt_s, 1, rtol=1e-5)
    assert np.argmax(template[0]) > np.argmax(template[-1])
    expected = KDM_HZ*p.dm*(g.freqs_hz**-2-g.freqs_hz[-1]**-2)+p.arrival_s
    centers = (template*g.times_s).sum(axis=1)/template.sum(axis=1)
    np.testing.assert_allclose(centers, expected, atol=g.dt_s)
    b, s, metadata = inject_pulse(a, g, p, target_snr=30, backend="reference", mode="additive")
    np.testing.assert_allclose(b-a, s, rtol=1e-7, atol=1e-12)
    assert np.isclose(np.linalg.norm(s)*np.sqrt(2), 30)
    assert metadata["ideal_snr"] == pytest.approx(30)


def test_simpulse_against_reference():
    pytest.importorskip("simpulse")
    g, p = fixture()
    a = render_pulse(g, p)
    b = render_pulse(g, p, backend="reference")
    np.testing.assert_allclose(a.sum(axis=1)*g.dt_s, 1, rtol=.03)
    assert np.linalg.norm(a-b)/np.linalg.norm(b) < .12


def test_simpulse_scattering():
    pytest.importorskip("simpulse")
    g = choose_fft_grid(1.399e9, 1.401e9, 280, .02)
    a = render_pulse(g, Pulse(300, .005, 20e-6))
    b = render_pulse(g, Pulse(300, .005, 20e-6, scattering_ms=.2))
    assert (b*g.times_s).sum()/b.sum() > (a*g.times_s).sum()/a.sum()


def test_independent_threshold_and_interval():
    from frb_hough.sensitivity import empirical_threshold, efficiency
    assert empirical_threshold(np.arange(99), .01) > 98
    with pytest.raises(ValueError):
        empirical_threshold(np.arange(8), .01)
    result = efficiency([{"found": True}, {"found": False}])
    assert result["lower"] < .5 < result["upper"]
    assert result["efficiency"] == .5


@pytest.mark.parametrize("backend", ["reference", "simpulse"])
def test_blind_recovery(backend):
    if backend == "simpulse":
        pytest.importorskip("simpulse")
    g, p = fixture()
    noise = simulate_fft_noise(g, seed=42)
    d, _, _ = inject_pulse(noise, g, p, target_snr=150, backend=backend)
    cfg = Config(dm_min=280, dm_max=320, epoch_fraction=.5)
    result = recover(d, g, cfg)
    assert result["max_cr"] > 10
    match = match_injection(result, p, dm_tolerance=10, time_tolerance_s=3*g.dt_s,
                           cr_threshold=10)
    assert match["found"]  # smoke-test cutoff, NOT a calibrated threshold
