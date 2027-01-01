"""Reproducible toy comparison: same injection and noise for both statistics.

This is not an astronomical sensitivity estimate. It assumes independent
Gaussian pixels, an epoch at which the track crosses the search band, no RFI,
and fixed pulse width, DM and time. For each statistic use the noise-only
maximum over its entire map to estimate a threshold at a specified FAP.
Independent noise draws measure achieved FAP. Injection recovery requires
both an above-threshold maximum AND correct time/DM.
"""
import argparse

import numpy as np

from frb_hough import Config, search_spectrum
from frb_hough.utils import KDM_HZ, k_to_DM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--fap", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if args.trials < 20 or not 0 < args.fap < 1:
        parser.error("need at least 20 trials and 0 < fap < 1")

    rng = np.random.default_rng(args.seed)
    freqs = np.linspace(1.2e9, 1.7e9, 48)
    times = np.arange(0, 1, .004)
    dm, top = 300., .2
    arrival = top + KDM_HZ*dm*(freqs**-2 - freqs[-1]**-2)
    pulse = np.exp(-.5*((times[None, :]-arrival[:, None])/.006)**2)
    stats = ["peaks", "intensity"]
    configs = {s: Config(dm_min=150, dm_max=600, statistic=s) for s in stats}

    def measure(dyn, stat):
        result = search_spectrum(dyn, times/86400, freqs, configs[stat],
                                 epoch_mjd=.4/86400)
        if not result["cand"].shape[1]:
            return -np.inf, False
        x, k, cr, epoch = result["cand"][[0, 3, 5, 8], 0]
        recovered_top = epoch*86400 + (freqs[-1]**-2-x)/(2*k)
        coincident = abs(k_to_DM(k)/dm-1) < .08 and abs(recovered_top-top) < .02
        return cr, coincident

    calibration = {s: [] for s in stats}
    for _ in range(args.trials):
        noise = rng.normal(size=pulse.shape)
        for s in stats:
            calibration[s].append(measure(noise, s)[0])
    thresholds = {s: np.quantile(calibration[s], 1-args.fap, method="higher") for s in stats}
    print("Thresholds from independent noise calibration:", thresholds)

    for amplitude in [0., .5, 1., 2.]:
        count = dict.fromkeys(stats, 0)
        for _ in range(args.trials):
            dyn = rng.normal(size=pulse.shape) + amplitude*pulse
            for s in stats:
                cr, coincidence = measure(dyn, s)
                count[s] += cr > thresholds[s] and (amplitude == 0 or coincidence)
        print(f"Amplitude={amplitude:g}: " +
              ", ".join(f"{s} {count[s]}/{args.trials}" for s in stats))
    print("Amplitude=0 reports independent noise FAP; others report detection efficiency.")


if __name__ == "__main__":
    main()
