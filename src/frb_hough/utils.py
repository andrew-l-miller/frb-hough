"""Numerical helpers extracted from pyhough_FRB_BinaryGFHv2(2).ipynb."""

import numpy as np
from scipy.special import ndtr
import matplotlib.pyplot as plt

KDM_HZ = 4.148808e15


def DM_to_k(DM):
    return 1.0 / (2.0 * KDM_HZ * np.asarray(DM, dtype=float))


def k_to_DM(k):
    return 1.0 / (2.0 * KDM_HZ * np.asarray(k, dtype=float))


def abs_fdot(f_hz, DM):
    return DM_to_k(DM) * np.asarray(f_hz, dtype=float)**3


def block_average_frequency(data, freqs, factor):
    if factor <= 1:
        return data, freqs

    nf = (data.shape[0] // factor) * factor

    data = data[:nf]
    freqs = freqs[:nf]

    data = data.reshape(nf // factor, factor, data.shape[1]).mean(axis=1)
    freqs = freqs.reshape(nf // factor, factor).mean(axis=1)

    return data, freqs


def block_average_time(data, times, factor):
    if factor <= 1:
        return data, times

    nt = (data.shape[1] // factor) * factor

    data = data[:, :nt]
    times = times[:nt]

    data = data.reshape(data.shape[0], nt // factor, factor).mean(axis=2)
    times = times.reshape(nt // factor, factor).mean(axis=1)

    return data, times


def calc_p0_gaussian(theta_thr, mu=0.0, sigma=1.0):
    """
    Probability of a Gaussian-distributed bin exceeding
    theta_thr and being a local maximum over its two neighbors.
    """
    z = (theta_thr - mu) / sigma
    p0 = (1.0 - ndtr(z)**3) / 3.0
    return p0


KDM = 4.148808e3  # s MHz^2 / (pc cm^-3)


def dedisperse_dynamic_spectrum(dyn, times_sec, freqs_mhz, dm, dt_native,
                                 t_ref=None, plot=False, plot_window=0.1):
    """Incoherently dedisperse a dynamic spectrum and average over frequency.

    Returns (dedisp, delay, shift) — frequency-averaged time series,
    per-channel delay [s], and per-channel integer bin shift.
    """
    dyn, times_sec, freqs_mhz = map(np.asarray, (dyn, times_sec, freqs_mhz))
    if dyn.shape != (len(freqs_mhz), len(times_sec)):
        raise ValueError("dyn must have shape (len(freqs_mhz), len(times_sec))")

    delay = KDM * dm * (freqs_mhz**-2 - freqs_mhz.max()**-2)
    shift = np.rint(delay / dt_native).astype(int)
    print("Dispersion sweep across band:", delay.max() - delay.min(), "s")

    dedisp = np.zeros(dyn.shape[1])
    nused = np.zeros(dyn.shape[1], dtype=int)
    for row, s in zip(dyn, shift):
        if abs(s) >= len(dedisp):
            continue
        if s >= 0:
            dedisp[:len(dedisp)-s] += row[s:] if s else row
            nused[:len(nused)-s] += 1
        else:
            dedisp[-s:] += row[:s]
            nused[-s:] += 1
    good = nused > 0
    dedisp[good] /= nused[good]

    if plot:
        mask = (slice(None) if t_ref is None else
                (times_sec > t_ref - plot_window) & (times_sec < t_ref + plot_window))
        plt.figure(figsize=(12, 4))
        plt.plot(times_sec[mask], dedisp[mask], lw=1)
        if t_ref is not None:
            plt.axvline(t_ref, ls="--", label=f"t_ref = {t_ref:.3f} s",color='r')
            plt.legend()
        plt.xlabel("Time [s]"); plt.ylabel("Frequency-averaged intensity")
        plt.title(f"Dedispersed at DM = {dm:g}")
        plt.tight_layout(); plt.show()

    return dedisp, delay, shift

def plot_frb_recovery(csv_path="frb_results.csv",
                      output_path="frb_parameter_recovery.pdf",
                      radius=3, timing_err_ms=43.2, show=False):

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path).sort_values("burst_id").copy()
    found = df["found"].astype(str).str.lower().eq("true")
    ids = df["burst_id"].to_numpy()
    colors = np.where(found, "tab:blue", "tab:red")

    def choose(recovered, nearest):
        return np.where(found, df.get(recovered, np.nan), df.get(nearest, np.nan))

    dm = choose("recovered_dm", "nearest_candidate_dm")
    mjd = choose("recovered_tref_mjd_1712", "nearest_candidate_tref_mjd")
    dist = choose("dist_hough_bins", "nearest_candidate_dist_bins")

    delta_dm = dm - df["paper_dm"]
    delta_t = (mjd - df["paper_mjd"]) * 86400e3
    delta_r1 = (
    -df["locator_discrepancy_s"].to_numpy() * 1e3
    if "locator_discrepancy_s" in df.columns
    else None
)

    fig, ax = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                           gridspec_kw={"hspace": 0.1})

    for a, y, ylabel in zip(
        ax,
        [delta_dm, delta_t, dist],
        [r"$\Delta \mathrm{DM}$ [pc cm$^{-3}$]",
         r"$\Delta t$ [ms]", "Coincidence distance [bins]"]
    ):
        a.scatter(ids, y, c=colors, s=45, zorder=3)
        a.set_ylabel(ylabel)
        a.grid(alpha=0.2)

    ax[0].axhline(0, color="black", ls="--", lw=1)
    # ax[0].set_title("FRB parameter recovery")

    ax[1].axhline(0, color="black", ls="--", lw=1)
    ax[1].axhspan(-timing_err_ms, timing_err_ms, color="orange",
                  alpha=0.15, label="Paper timing uncertainty")
    if delta_r1 is not None:
        ax[1].scatter(ids, delta_r1, marker="_", color="green", s=100,
                    label="R1 time at 1712 MHz")
        ax[1].legend(fontsize=9)

    ax[2].axhline(radius, color="tab:red", ls="--",
                  label=f"{radius:g}-bin threshold")
    ax[2].legend(fontsize=9)
    ax[2].set_xticks(ids)
    ax[2].set_xlim(ids.min() - 0.7, ids.max() + 0.7)
    ax[2].set_xlabel("FRB ID")

    from matplotlib.lines import Line2D
    ax[0].legend(handles=[
        Line2D([], [], marker="o", ls="", color=c, label=label)
        for c, label in [("tab:blue", "Recovered"),
                         ("tab:red", "Not recovered")]
    ])

    fig.savefig(output_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    print(f"Saved: {output_path}")
    return df

def plot_cr_vs_snr(csv_path, paper_table, output_path="frb_cr_vs_snr.pdf", show=False):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    df = pd.read_csv(csv_path)
    paper = pd.read_csv(paper_table)
    snr_col = "paper_snr"
    if snr_col is None:
        raise ValueError(f"No S/N column found in paper table: {list(paper.columns)}")

    df = df.merge(paper[["burst_id", snr_col]], on="burst_id", how="left")
    found = df["found"].astype(str).str.lower().eq("true")

    cr = np.where(found, df.get("recovered_cr", np.nan), df.get("nearest_candidate_cr", np.nan))
    snr = pd.to_numeric(df[snr_col], errors="coerce").to_numpy()
    valid = np.isfinite(cr) & np.isfinite(snr)

    fig, ax = plt.subplots(figsize=(8, 6))
    for mask, color, label in [(found, "tab:blue", "Recovered"),
                               (~found, "tab:red", "Not recovered")]:
        m = mask & valid
        ax.scatter(snr[m], cr[m], s=55, color=color, label=label)

    # for x, y, bid in zip(snr[valid], cr[valid], df.loc[valid, "burst_id"]):
    #     ax.annotate(str(bid), (x, y), xytext=(4, 4),
    #                 textcoords="offset points", fontsize=8)

    if valid.sum() >= 3:
        rho, p = spearmanr(snr[valid], cr[valid])
        # ax.set_title(f"CR vs published S/N  (Spearman ρ={rho:.2f}, p={p:.2g})")

    ax.set(xlabel="Published burst S/N", ylabel="Hough candidate CR")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved: {output_path}")
