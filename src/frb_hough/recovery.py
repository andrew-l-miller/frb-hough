"""Blind ranking in a fixed window, followed by optional injection matching."""
from dataclasses import replace
import numpy as np
from .pipeline import Config, search_spectrum
from .utils import k_to_DM


def recover(data, grid, config=Config(), *, epoch_s=None, max_map_cells=5_000_000):
    """Recover all ranked candidates in one fixed observation window.

    No injected parameters are passed into the Hough search. Default epoch is
    the middle of the time grid, independent of the data; for long searches
    use overlapping windows. Returns candidates in CR order with times
    referenced to the highest channel center.
    """
    # Bound the estimated nonuniform Hough map before allocating its arrays.
    nk = max(2, int(np.ceil(np.log(config.dm_max/config.dm_min) /
                            (config.n*np.log1p(grid.df_hz/grid.freqs_hz[-1])))) + 1)
    estimated_cells = nk * grid.nchan
    if estimated_cells > max_map_cells:
        raise MemoryError(f"Estimated Hough map: {estimated_cells:,} cells; limit {max_map_cells:,}. "
                          "Split the DM range/band or explicitly increase max_map_cells.")
    if epoch_s is None:
        epoch_s = float(np.mean(grid.times_s[[0, -1]]))
    fraction = (epoch_s-grid.times_s[0])/(grid.times_s[-1]-grid.times_s[0])
    config = replace(config, epoch_fraction=float(fraction))
    result = search_spectrum(data, grid.times_s / 86400., grid.freqs_hz,
                             config, epoch_mjd=epoch_s / 86400.)
    c = result["cand"]
    if c.shape[1]:
        order = np.argsort(-c[5], kind="stable")
        c = c[:, order]
        dm = k_to_DM(c[3])
        arrival = c[8]*86400 + (grid.freqs_hz[-1]**-2-c[0])/(2*c[3])
    else:
        dm, arrival = np.empty(0), np.empty(0)
    result.update(ranked_candidates=c, candidate_dm=dm, candidate_arrival_s=arrival,
                  max_cr=float(c[5,0]) if c.shape[1] else -np.inf,
                  epoch_s=float(epoch_s))
    return result


def match_injection(result, pulse, *, dm_tolerance, time_tolerance_s, cr_threshold):
    """Match after recovery with independently prescribed absolute tolerances.

    Returns the loudest selected candidate satisfying both parameter tolerances
    and the threshold; also reports whether the globally loudest candidate
    passes those conditions. The threshold should come from independent noise
    trials, never from the injection being evaluated.
    """
    if not np.all(np.isfinite([dm_tolerance, time_tolerance_s, cr_threshold])) or min(dm_tolerance, time_tolerance_s) < 0:
        raise ValueError("Require finite threshold and nonnegative tolerances.")
    c = result["ranked_candidates"]
    ok = ((np.abs(result["candidate_dm"]-pulse.dm) <= dm_tolerance)
          & (np.abs(result["candidate_arrival_s"]-pulse.arrival_s) <= time_tolerance_s)
          & (c[5] >= cr_threshold))
    indices = np.flatnonzero(ok)
    return {"found": bool(len(indices)), "best_index": int(indices[0]) if len(indices) else None,
            "loudest_matches": bool(len(ok) and ok[0])}
