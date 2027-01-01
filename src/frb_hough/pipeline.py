"""One-burst BinaryGFH pipeline, refactored from the user's notebook.

Uses the original pyhough Hough routines and the notebook's CR/candidate helpers.
Published arrival times are at 1712 MHz; R1_filelist offsets locate pulse
starts at the highest original filterbank channel. They are not interchangeable.
"""

from dataclasses import dataclass
from typing import Optional
from pathlib import Path
import numpy as np
from pyhough import pm, gfh, cand_sel

from .utils import (
    KDM_HZ, DM_to_k, k_to_DM, abs_fdot,
    block_average_frequency, block_average_time,
)


@dataclass(frozen=True)
class Config:
    # The current DM conversion assumes f^(-2) cold-plasma dispersion.
    n: float = 3.0
    dm_min: float = 100.0
    dm_max: float = 1000.0
    minf_mhz: Optional[float] = None
    maxf_mhz: Optional[float] = None
    # Time window relative to the R1 pulse-start offset [s].
    window_before_s: float = 0.1
    window_after_s: float = 2.0
    threshold: float = 1.5
    tfft_mode: str = "chirp_limited"
    tfft_manual: float = 1e-5
    time_rebin: int = 1
    # Fraction of the interval used as the reference time.
    epoch_fraction: float = 0.15
    statistic: str = "peaks"  # or experimental "intensity"
    min_sep: int = 0
    candidate_fraction: float = 0.01
    coincidence_radius: float = 3.0
    paper_ref_hz: float = 1712e6
    timing_switch_threshold_s: float = 0.1
    paper_time_halfwidth_s: float = 0.5 * 1e-6 * 86400  # 43.2 ms
    r1_time_halfwidth_s: float = 0.5e-3                 # 0.5 ms

    def __post_init__(self):
        if self.n != 3:
            raise ValueError("Only n=3 (cold-plasma dispersion) is supported")
        if not np.all(np.isfinite([self.dm_min, self.dm_max])) or not 0 < self.dm_min < self.dm_max:
            raise ValueError("Require 0 < dm_min < dm_max")
        if not 0 < self.candidate_fraction <= 1:
            raise ValueError("candidate_fraction must lie in (0, 1]")
        if not 0 <= self.epoch_fraction <= 1:
            raise ValueError("epoch_fraction must lie in [0, 1]")
        if self.statistic not in {"peaks", "intensity"}:
            raise ValueError("statistic must be 'peaks' or 'intensity'")
        if self.time_rebin < 1 or int(self.time_rebin) != self.time_rebin:
            raise ValueError("time_rebin must be a positive integer")
        if self.min_sep < 0 or int(self.min_sep) != self.min_sep:
            raise ValueError("min_sep must be a nonnegative integer")
        if not np.isfinite(self.threshold):
            raise ValueError("threshold must be finite")
        if self.tfft_manual <= 0 or not np.isfinite(self.tfft_manual):
            raise ValueError("tfft_manual must be positive and finite")
        if self.window_before_s < 0 or self.window_after_s <= 0:
            raise ValueError("Invalid time window")
        if self.coincidence_radius < 0 or min(self.paper_time_halfwidth_s, self.r1_time_halfwidth_s) < 0:
            raise ValueError("Coincidence radius and timing halfwidths must be nonnegative")


def _local_width(grid, index):
    """Forward local grid spacing, backward at the last grid point."""
    grid = np.asarray(grid, dtype=float)
    if len(grid) < 2:
        raise ValueError("Need at least two grid points")
    j = min(index, len(grid) - 2)
    return abs(float(grid[j + 1] - grid[j]))


def _empty_result(base, status):
    return {**base, "status": status, "found": False,
            "n_candidates": 0, "n_coincident": 0}


def search_spectrum(dyn, times_mjd, freqs_hz, config=Config(), *,
                    epoch_mjd=None, legacy_peak_epoch=False):
    """Rank GFH candidates in an already channelized dynamic spectrum.

    No known DM or arrival time is required. Frequencies must increase and
    be uniformly spaced; dyn has shape (frequency, time). The caller chooses
    a window and (optionally) an epoch; the default epoch is fixed by the
    observation interval, not by the peaks. Scan overlapping windows for an
    untargeted long observation: a track must intersect the band at the epoch.

    Returns maps in (k, x) orientation and candidate rows in pyhough's layout.
    The intensity statistic is experimental, standardized for independent
    unit-variance radio intensities, NOT an exponential GW power significance.
    """
    dyn = np.asarray(dyn, dtype=float)
    times = np.asarray(times_mjd, dtype=float)
    freqs = np.asarray(freqs_hz, dtype=float)
    if (times.ndim != 1 or freqs.ndim != 1 or dyn.shape != (freqs.size, times.size)
            or min(freqs.size, times.size) < 3):
        raise ValueError("Require shape (frequency, time) with at least three samples per axis")
    if (not np.all(np.isfinite(dyn)) or not np.all(np.isfinite(times))
            or not np.all(np.isfinite(freqs))):
        raise ValueError("Nonfinite samples are not supported; clean or mask upstream")
    if np.any(np.diff(times) <= 0) or np.any(np.diff(freqs) <= 0) or freqs[0] <= 0:
        raise ValueError("Time and positive frequency axes must be strictly increasing")
    df = float((freqs[-1] - freqs[0]) / (len(freqs) - 1))
    if not np.allclose(np.diff(freqs), df, rtol=1e-8, atol=0):
        raise ValueError("Frequency grid must be uniformly spaced")
    dt = float(np.median(np.diff(times)) * 86400.0)
    dur = float((times[-1] - times[0]) * 86400.0 + dt)
    sigma = float(np.std(dyn))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Dynamic spectrum has zero/invalid standard deviation")
    cr_tf = (dyn - np.mean(dyn)) / sigma
    pm_times, pm_freqs, pm_pows, index = pm.make_peakmap_from_spectrogram(
        times, freqs, cr_tf, config.threshold)
    peakss = np.vstack((pm_times, pm_freqs, pm_pows))
    if epoch_mjd is None:
        epoch_axis = pm_times if legacy_peak_epoch and len(pm_times) else times
        epoch_mjd = float(epoch_axis.min() + config.epoch_fraction *
                          (epoch_axis.max() - epoch_axis.min()))
    if not np.isfinite(epoch_mjd) or not times[0] <= epoch_mjd <= times[-1]:
        raise ValueError("epoch_mjd must lie within the observation")

    # Construct the same multiplicative spacing used by pyhough's k-grid
    # generator, but bound it by the actual requested DM interval.
    kmin, kmax = map(float, DM_to_k([config.dm_max, config.dm_min]))
    log_step = config.n * np.log1p(df / freqs[-1])
    steps = int(np.ceil(np.log(kmax / kmin) / log_step))
    gridk = np.geomspace(kmin, kmax, max(2, steps + 1))
    hm_job = gfh.make_hm_job_struct(float(freqs[0]), float(freqs[-1]),
                                   1 / df, dur, config.n,
                                   config.epoch_fraction, gridk, float(epoch_mjd))
    # Peak selection excludes both frequency-edge bins. Estimate p0 over
    # exactly the eligible bins and use those bins in the null occupancy.
    p0emp = pm.calc_p0_empirical(np.ones(len(pm_freqs)), index, len(freqs) - 2)
    if config.statistic == "peaks":
        hmap, hm_job = gfh.LongT_GENERALIZED_fasthough_nonuni(peakss, hm_job)
        MU, ST = gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
            hm_job["gridx"], gridk, config.n - 1, 1 / df,
            {"tim": times, "freq_band": [freqs[0], freqs[-1]],
             "freqs": freqs[1:-1]}, float(epoch_mjd), p0emp)
        occupancy = None
    else:
        # The upstream dense accumulator accepts nonnegative powers.
        # Shift standardized radio intensity by a constant, accumulate,
        # then remove that exact constant per contributing pixel. Do NOT
        # use the upstream exponential-power CR or Gamma p-values.
        offset = max(0.0, -float(np.min(cr_tf)))
        total, occupancy, _, hm_job = gfh.full_power_gfh(
            times, freqs, cr_tf + offset, hm_job)
        hm_job["statistic"] = "radio_intensity_sum"
        hmap = total - offset * occupancy
        MU = np.zeros(hmap.T.shape)
        ST = np.sqrt(occupancy.T.astype(float))
    CR = cand_sel.critical_ratio(hmap, MU.T, ST.T)
    hm_job["MU"], hm_job["ST"] = MU, ST
    kcand = max(3, int(config.candidate_fraction * CR.size))
    # Selector's native orientation is (x,k); explicit transpose also
    # works for square maps. It already skips nonfinite cells.
    cand, cand_info = cand_sel.select_cands_global(
        CR.T, hm_job, kcand, min_sep=int(config.min_sep))
    return dict(CR=CR, hmap=hmap, hm_job=hm_job, MU=MU, ST=ST,
                cand=cand, cand_info=cand_info, cr_tf=cr_tf,
                peakss=peakss, p0emp=p0emp, occupancy=occupancy)


def analyze_frb(fil_path, r1_offset_s, paper_mjd, paper_dm, config=Config(),
                return_diagnostics=False, loaded=None):
    """Run the notebook's BinaryGFH analysis for one burst.

    Parameters
    ----------
    fil_path : path
        Original SIGPROC filterbank file.
    r1_offset_s : float
        Pulse-start locator from R1_filelist.txt, seconds from file start.
    paper_mjd, paper_dm : float
        Published arrival MJD (at 1712 MHz) and measured DM.
    config : Config
        Frequency/time cuts, Hough search settings, coincidence radius.
    return_diagnostics : bool
        If True, also return the Hough map, CR map, and candidates.

    Returns
    -------
    (result, diagnostics) : tuple
        A flat dictionary for the results CSV, plus optional arrays.

    The default selector ranks the global top 1% of map cells. The highest-CR coincident candidate wins.
    """
    # ------------------------------------------------------------------
    # 1. Read filterbank: frequency channels x time samples
    # ------------------------------------------------------------------
    fil_path = Path(fil_path)

    if loaded is None:
        from blimpy.waterfall import Waterfall

        wf = Waterfall(str(fil_path), max_load=1.0)
        freqs_mhz, raw = wf.grab_data()
        header = wf.header
    else:
        freqs_mhz, raw, header = loaded

    freqs_mhz = np.asarray(freqs_mhz, float)
    raw = np.squeeze(np.asarray(raw))
    if raw.ndim != 2 or len(freqs_mhz) not in raw.shape:
        raise ValueError(f"Unexpected data shape: {raw.shape}")
    dyn = raw.T if raw.shape[1] == len(freqs_mhz) else raw
    tstart_mjd = float(header["tstart"])
    dt_native = float(header["tsamp"])
    if not np.isfinite(dt_native) or dt_native <= 0 or not np.isfinite(tstart_mjd):
        raise ValueError("Invalid filterbank timing metadata")
    file_ref_hz = float(np.max(freqs_mhz) * 1e6)  # BEFORE frequency cuts
    if freqs_mhz[0] > freqs_mhz[-1]:
        freqs_mhz, dyn = freqs_mhz[::-1], dyn[::-1]
    freqs_hz = freqs_mhz * 1e6
    times_sec = np.arange(dyn.shape[1], dtype=float) * dt_native
    df_native = float(np.median(np.diff(freqs_hz)))

    # ------------------------------------------------------------------
    # 2. Crop the time-frequency map around the R1 pulse locator
    # ------------------------------------------------------------------
    fmask = np.ones(len(freqs_hz), bool)
    if config.minf_mhz is not None:
        fmask &= freqs_hz >= config.minf_mhz * 1e6
    if config.maxf_mhz is not None:
        fmask &= freqs_hz <= config.maxf_mhz * 1e6
    # Targeted crop: uses published timing if the R1 discrepancy is large.

    # Convert the paper's 1712-MHz arrival time to the
    # highest frequency in the original filterbank.
    paper_t_file_ref_s = (
        (float(paper_mjd) - tstart_mjd) * 86400.0
        + KDM_HZ * float(paper_dm)
        * (file_ref_hz**-2 - config.paper_ref_hz**-2)
    )

    locator_discrepancy_s = paper_t_file_ref_s - float(r1_offset_s)

    use_paper_time = (
        abs(locator_discrepancy_s) > config.timing_switch_threshold_s
    )

    chosen_locator_s = (
        paper_t_file_ref_s if use_paper_time else float(r1_offset_s)
    )

    print(
        f"R1-paper discrepancy: {locator_discrepancy_s:+.6f} s; "
    )

    i1 = np.searchsorted(
        times_sec, chosen_locator_s - config.window_before_s
    )
    i2 = np.searchsorted(
        times_sec, chosen_locator_s + config.window_after_s
    )

    tmask = np.zeros(len(times_sec), dtype=bool)
    tmask[i1:i2] = True
    if np.count_nonzero(fmask) < 3 or np.count_nonzero(tmask) < 3:
        raise ValueError("Too few frequency/time samples after cuts")
    dyn = dyn[fmask][:, tmask]
    freqs_hz = freqs_hz[fmask]
    times_sec = times_sec[tmask]  # absolute offset from filterbank start
    # ------------------------------------------------------------------
    # 3. Choose frequency resolution and rebin the dynamic spectrum
    # ------------------------------------------------------------------
    maxf = float(freqs_hz.max())
    fdot_max = float(abs_fdot(maxf, config.dm_min))
    tfft_chirp = 1 / np.sqrt(fdot_max)
    tfft_native = 1 / df_native
    if config.tfft_mode == "chirp_limited":
        target_tfft = tfft_chirp
    elif config.tfft_mode == "native":
        target_tfft = tfft_native
    elif config.tfft_mode == "manual":
        target_tfft = config.tfft_manual
    else:
        raise ValueError(f"Unknown tfft_mode: {config.tfft_mode}")
    freq_rebin = max(1, int(np.round((1 / target_tfft) / df_native)))
    dyn, freqs_hz = block_average_frequency(dyn, freqs_hz, freq_rebin)
    dyn, times_sec = block_average_time(dyn, times_sec, int(config.time_rebin))
    if len(times_sec) < 3 or len(freqs_hz) < 3:
        raise ValueError("Too few samples after rebinning")

    # 4–7. Compute the map, preserving the legacy peak-based epoch for
    # targeted recovery (blind search_spectrum instead uses the time interval).
    times_mjd = tstart_mjd + times_sec / 86400.0
    search = search_spectrum(dyn, times_mjd, freqs_hz, config,
                             legacy_peak_epoch=True)
    CR, hmap, info = search["CR"], search["hmap"], search["hm_job"]
    hm_job = info
    gridk, epoch = info["gridk"], info["epoch"]
    MU, ST = search["MU"], search["ST"]
    cr_tf, peakss = search["cr_tf"], search["peakss"]
    pm_times, pm_freqs, pm_pows = peakss
    p0emp = search["p0emp"]
    cand, cand_info = search["cand"], search["cand_info"]

    # --------------------------------------------------------------
    # 8. Expected FRB coordinates: same convention as the notebook
    # --------------------------------------------------------------

    k_true = float(DM_to_k(paper_dm))

    # R1 arrival time at the highest original filterbank frequency
    t_r1_mjd = tstart_mjd + float(r1_offset_s) / 86400.0

    # Expected Hough coordinate from R1
    x_r1 = (
        file_ref_hz**(-2)
        + (config.n - 1) * k_true
        * (epoch - t_r1_mjd) * 86400.0
    )

    # Expected Hough coordinate from paper MJD at 1712 MHz
    x_paper = (
        config.paper_ref_hz**(-2)
        + (config.n - 1) * k_true
        * (epoch - float(paper_mjd)) * 86400.0
    )

    # Retain R1 reference for existing diagnostics
    x_true = x_r1
    f0_true = x_true**(-1 / (config.n - 1)) if x_true > 0 else np.nan

    base = dict(filename=fil_path.name, r1_offset_s=float(r1_offset_s),
                paper_mjd=float(paper_mjd), paper_dm=float(paper_dm),
                epoch_mjd=epoch, file_ref_mhz=file_ref_hz / 1e6,
                paper_ref_mhz=config.paper_ref_hz / 1e6,
                expected_x0=x_true, expected_k=k_true,
                expected_f0_mhz=f0_true / 1e6,
                peak_cr_map=float(np.nanmax(CR)) if np.isfinite(CR).any() else np.nan,
                freq_rebin=freq_rebin, time_rebin=config.time_rebin,
                n_peaks=len(pm_times), nx=len(info["gridx"]), nk=len(gridk))

    # 9. Candidate selection was performed by search_spectrum.
    base.update(statistic=config.statistic, candidate_fraction=config.candidate_fraction,
                locator_discrepancy_s=float(locator_discrepancy_s),
                crop_reference="paper" if use_paper_time else "R1")

    diag = None
    if return_diagnostics:
        diag = {
            "CR": CR, "hmap": hmap, "info": info, "cand": cand,
            "times_mjd": times_mjd, "times_sec": times_sec,
            "freqs_hz": freqs_hz, "dyn": dyn, "cr_tf": cr_tf,
            "peakss": peakss, "pm_times": pm_times,
            "pm_freqs": pm_freqs, "pm_pows": pm_pows,
            "hm_job": hm_job, "MU": MU, "ST": ST,
            "p0emp": p0emp, "gridk": gridk,
            "x_r1": x_r1, "x_paper": x_paper,
            "k_true": k_true, "epoch": epoch,
            "file_ref_hz": file_ref_hz,
            "paper_t_file_ref_s": paper_t_file_ref_s,
            "locator_discrepancy_s": locator_discrepancy_s,
            "chosen_locator_s": chosen_locator_s,
            "use_paper_time": use_paper_time,
            "cand_info": cand_info,
            "crop_reference": "paper" if use_paper_time else "R1",
            "tstart_mjd": tstart_mjd,
        }

    base["n_candidates"] = int(cand.shape[1])
    if cand.shape[1] == 0:
        result = {**_empty_result(base, "no_candidates"),
                  "n_candidates": 0}
        return result,diag

    # ------------------------------------------------------------------
    # 10. Keep candidates within either timing interval + 3 Hough bins
    # ------------------------------------------------------------------
    # Candidate rows (pyhough.cand_sel): x0=0, k=3, CR=5, dk=7, dx=12, f0=13.
    dx_c = np.abs(cand[12])
    dk_c = np.abs(cand[7])

    # R1 and paper timing uncertainties
    dt_r1 = config.r1_time_halfwidth_s
    dt_paper = config.paper_time_halfwidth_s


    # Convert timing intervals to x0 intervals
    width_r1 = (config.n - 1) * abs(k_true) * dt_r1
    width_paper = (config.n - 1) * abs(k_true) * dt_paper

    with np.errstate(divide="ignore", invalid="ignore"):

        # DM / k distance (same for both timing references)
        dist_k_all = np.abs(cand[3] - k_true) / dk_c

        # Original R1 distance, retained for diagnostics
        dist_x_all = np.abs(cand[0] - x_r1) / dx_c
        dist_all = np.hypot(dist_x_all, dist_k_all)

        # Distance to the R1 timing interval
        dist_x_r1 = (
            np.maximum(0.0, np.abs(cand[0] - x_r1) - width_r1)
            / dx_c
        )
        dist_r1 = np.hypot(dist_x_r1, dist_k_all)

        # Distance to the paper timing interval
        dist_x_paper = (
            np.maximum(0.0, np.abs(cand[0] - x_paper) - width_paper)
            / dx_c
        )
        dist_paper = np.hypot(dist_x_paper, dist_k_all)

        # Candidate is allowed to match either interval
        dist_interval = np.minimum(dist_r1, dist_paper)

        if diag is not None:
            diag.update({
            "dist_x_all": dist_x_all, "dist_k_all": dist_k_all,
            "dist_all": dist_all, "dist_r1": dist_r1,
            "dist_paper": dist_paper, "dist_interval": dist_interval,
            "width_r1": width_r1, "width_paper": width_paper,
        })
    original_coincident = np.flatnonzero(
        np.isfinite(dist_all)
        & (dist_all <= config.coincidence_radius)
    )

    coincident = np.flatnonzero(
        np.isfinite(dist_interval)
        & (dist_interval <= config.coincidence_radius)
    )

    # Nearest selected candidate, regardless of recovery status
    if not np.isfinite(dist_interval).any():
        return {**base, "status": "no_valid_candidate_distance", "found": False,
                "n_coincident": 0}, diag
    nearest_idx = int(np.nanargmin(np.where(np.isfinite(dist_interval), dist_interval, np.nan)))
    nearest = cand[:, nearest_idx]

    nearest_x = float(nearest[0])
    nearest_k = float(nearest[3])

    nearest_tref_mjd = (
        epoch
        + (config.paper_ref_hz**(-2) - nearest_x)
        / ((config.n - 1) * nearest_k * 86400.0)
    )

    base.update({
        "nearest_candidate_index": nearest_idx,
        "nearest_candidate_cr": float(nearest[5]),
        "nearest_candidate_dm": float(k_to_DM(nearest_k)),
        "nearest_candidate_f0_mhz": float(nearest[13] / 1e6),
        "nearest_candidate_tref_mjd": nearest_tref_mjd,
        "nearest_candidate_dist_bins": float(dist_interval[nearest_idx]),
})

    found_candidate = bool(len(coincident))
    base["found_candidate"] = found_candidate

    if diag is not None:
        diag.update({
        "coincident": coincident,
        "original_coincident": original_coincident,
    })

    print("Nearest R1 distance:", np.nanmin(dist_r1))
    print("Nearest paper distance:", np.nanmin(dist_paper))
    print("Nearest combined distance:", np.nanmin(dist_interval))
    print("R1 coincidences:",
        np.count_nonzero(dist_r1 <= config.coincidence_radius))
    print("Paper coincidences:",
        np.count_nonzero(dist_paper <= config.coincidence_radius))


    print("Expected f0 [MHz]:", f0_true / 1e6)
    print("Expected DM:", paper_dm)
    print("Number of selected candidates:", cand.shape[1])
    print("Nearest candidate distance [bins]:", np.nanmin(dist_all))
    print("Maximum candidate CR:", np.nanmax(cand[5]))
    print("Coincidence radius [bins]:", config.coincidence_radius)


    base["n_coincident"] = len(coincident)

    if not found_candidate:
        result = {
            **base,
            "status": "no_coincident_candidate",
            "found": False,
            "nearest_candidate_bins": float(np.nanmin(dist_interval)),
        }
        return result, diag
    # ------------------------------------------------------------------
    # 11. Report recovered physical parameters and local grid-bin offsets
    # ------------------------------------------------------------------
    best_index = int(coincident[np.argmax(cand[5, coincident])])
    best = cand[:, best_index]
    x_rec, k_rec = float(best[0]), float(best[3])
    dm_rec = float(k_to_DM(k_rec))
    tref_rec_mjd = epoch + (config.paper_ref_hz**(-2) - x_rec) / (
        (config.n - 1) * k_rec * 86400)
    tref_rec_s = (tref_rec_mjd - tstart_mjd) * 86400
    # Use candidate-local grid widths for the reported coordinate distances.
    dx, dk = float(abs(best[12])), float(abs(best[7]))
    dtref_bin_s = dx / ((config.n - 1) * abs(k_rec))
    ddm_bin = abs(float(k_to_DM(k_rec + dk)) - dm_rec)
    result = {**base, "status": "found", "found": True,
              "best_candidate_index": best_index,
              "recovered_cr": float(best[5]),
              "recovered_x0": x_rec, "recovered_k": k_rec,
              "recovered_f0_mhz": float(best[13] / 1e6),
              "recovered_dm": dm_rec,
              "recovered_tref_mjd_1712": float(tref_rec_mjd),
              "recovered_tref_s_from_file": float(tref_rec_s),
              "tref_residual_ms": float((tref_rec_mjd - paper_mjd) * 86400 * 1e3),
              "dm_residual": dm_rec - float(paper_dm),
              "dx": dx, "dk": dk,
              "dtref_bin_s": dtref_bin_s, "ddm_bin": ddm_bin,
              "dist_x_bins": float(dist_x_all[best_index]),
              "dist_k_bins": float(dist_k_all[best_index]),
              "dist_hough_bins": float(dist_interval[best_index]),
              "dist_r1_bins": float(dist_r1[best_index]),
              "dist_paper_bins": float(dist_paper[best_index]),
              "coincident_r1": bool(dist_r1[best_index] <= config.coincidence_radius),
              "coincident_paper": bool(dist_paper[best_index] <= config.coincidence_radius),
              "dist_tref_bins": abs((tref_rec_mjd - paper_mjd) * 86400) / dtref_bin_s,
              "dist_dm_bins": abs(dm_rec - paper_dm) / ddm_bin,
              "coincident_under_original_rule": bool(best_index in original_coincident),
              "dist_hough_bins_original": float(dist_all[best_index]),
              "dist_hough_bins_with_time_window": float(dist_interval[best_index])}
    return result, diag
