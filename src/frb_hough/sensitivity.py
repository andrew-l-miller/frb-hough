"""Monte Carlo building blocks for fixed-window detection-efficiency studies."""
import numpy as np
from scipy.stats import norm
from .simulation import simulate_noise
from .injections import inject_pulse
from .recovery import recover, match_injection


def noise_maxima(grid, config, *, seeds, n_pol=2, mean_power=1.):
    """Independent noise-only loudest CRs, using the SAME search as injections."""
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct noise-calibration seeds.")
    return np.asarray([recover(simulate_noise(grid, seed=seed, n_pol=n_pol,
                       mean_power=mean_power), grid, config)["max_cr"]
                       for seed in seeds])


def empirical_threshold(maxima, false_alarm):
    """Conservative one-window threshold from exchangeable null maxima.

    Select order statistic k=ceil((n+1)*(1-alpha)); require a strictly
    larger CR than that value (including when the statistic is discrete).
    At least ceil(1/alpha)-1 null trials are required. This is an unconditional
    rank-based bound, not a confidence interval for a realized threshold.
    """
    values = np.sort(np.asarray(maxima, float))
    if values.ndim != 1 or not len(values) or np.any(np.isnan(values)) or not 0 < false_alarm < 1:
        raise ValueError("Require nonempty null maxima and 0 < false_alarm < 1.")
    k = int(np.ceil((len(values)+1)*(1-false_alarm)))
    if k > len(values):
        raise ValueError("Too few independent null trials for this false-alarm level.")
    return float(np.nextafter(values[k-1], np.inf))


def injection_trials(grid, config, pulses, *, seeds, cr_threshold,
                     dm_tolerance, time_tolerance_s, n_pol=2, mean_power=1.,
                     backend="simpulse", mode="radiometer", target_snr=None,
                     fluence=None):
    """Evaluate a caller-supplied pulse population at one amplitude.

    Use unique seeds disjoint from the null calibration; sample the pulse
    population independently of the noise. Returns per-trial measurements,
    including truth-match and global loudest-match indicators.
    """
    pulses, seeds = list(pulses), list(seeds)
    if len(pulses) != len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Provide one distinct integer seed per pulse.")
    rows = []
    for pulse, seed in zip(pulses, seeds):
        noise = simulate_noise(grid, n_pol=n_pol, mean_power=mean_power, seed=seed)
        data, _, meta = inject_pulse(noise, grid, pulse, n_pol=n_pol,
                        mean_power=mean_power, target_snr=target_snr,
                        fluence=fluence, backend=backend, mode=mode)
        result = recover(data, grid, config)
        match = match_injection(result, pulse, dm_tolerance=dm_tolerance,
                              time_tolerance_s=time_tolerance_s, cr_threshold=cr_threshold)
        idx = match["best_index"]
        rows.append(dict(seed=seed, dm=pulse.dm, arrival_s=pulse.arrival_s,
                         max_cr=result["max_cr"], **meta, **match,
                         recovered_dm=float(result["candidate_dm"][idx]) if idx is not None else np.nan,
                         recovered_arrival_s=float(result["candidate_arrival_s"][idx]) if idx is not None else np.nan))
    return rows


def efficiency(rows, *, confidence=.95, loudest_only=False):
    """Detection fraction and two-sided Wilson binomial interval."""
    n = len(rows)
    if not n or not 0 < confidence < 1:
        raise ValueError("Require trials and 0 < confidence < 1.")
    key = "loudest_matches" if loudest_only else "found"
    count = sum(bool(row[key]) for row in rows)
    p = count/n
    z = norm.ppf((1+confidence)/2)
    denom = 1+z*z/n
    center = (p+z*z/(2*n))/denom
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return dict(found=count, trials=n, efficiency=p,
                lower=max(0., center-half), upper=min(1., center+half))
