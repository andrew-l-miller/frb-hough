# Simulating FRBs and measuring detection efficiency

The simulation API operates on an ideal **channelized intensity** filterbank
with ascending frequency centers in Hz and bin-center times in seconds.
No external observation data are required.

## Installation

Start with the [step-by-step installation guide](install_simpulse.md).
It explains how to create a Python environment, install FRB-Hough,
compile Simpulse from its original source, verify the installation,
run the tests and open the notebook. No telescope data are needed.

The notebook defaults to Simpulse; it never silently replaces it with an
approximation. An explicitly selected `backend="reference"` is an independent
numerical cold-plasma Gaussian model for zero scattering only. Both backends
integrate over finite time samples and frequency channels.

## Model and convention

- Complex baseband voltages: independent circular Gaussian samples and
  polarizations; rectangular, non-overlapping unitary FFTs.
- Critical sampling: bandwidth B, FFT size N, TFFT=N/B, channel width
  df=1/TFFT, and time bin dt=n_avg*TFFT. The cold plasma derivative is
  |fdot|=f^3/(2 K_DM DM). We require |fdot| dt <= df. For n_avg=1,
  TFFT <= 1/sqrt(|fdot|). The fastest sweep is at the highest band edge
  and lowest searched DM. Round N down to avoid violating the bound.
- Detected power: Gamma(shape=n_pol*n_avg, scale=mean_power/shape).
  Generating the Gamma pixels directly is equivalent in distribution
  to the independent white-voltage FFT model and is much faster for
  Monte Carlo. This does not model PFB leakage, correlated channels,
  colored noise, RFI, quantization, or telescope-specific bandpasses.
- Simpulse renders expected excess **intensity**, not coherent voltages.
  Width is the intrinsic Gaussian sigma in seconds, scattering is in ms
  at 1 GHz, arrival is at the highest channel center, and fluence is in
  intensity units times seconds (not calibrated Jy s unless the input
  intensity scale is calibrated). The default radiometer injection mode
  includes signal-dependent noise via P'=P(1+S/mean_power); additive
  mode P'=P+S is a weak-signal approximation.
- Optional target SNR is the ideal known-template, weak-signal SNR
  sqrt(sum(S_i^2/sigma_noise^2)). It is neither measured dedispersed SNR
  nor Hough CR. Report fluence as well as SNR when comparing resolutions.
- Recovery is truth-blind within a fixed window, but a track must
  cross the band at the reference epoch. For long observations scan
  overlapping windows, and calibrate the maximum across all windows.
  Match recovered candidates to injected truth only after the search.

## Validation and sensitivity

Open [the simulation notebook](../tutorials/simulate_and_recover_frb.ipynb).
It compares voltage-FFT and Gamma noise, checks the chirp constraint, injects
one burst, and compares noise-only and injected Hough maps. A single
successful recovery is a smoke test, not a measured detection probability.

For sensitivity, fix the search range, grid, statistic, threshold rule,
windowing, and matching tolerances before drawing the injections.
Calibrate the loudest CR using independent noise-only simulations;
use disjoint injection seeds, randomize physically relevant burst times
and parameters, and report recoveries/trials with binomial uncertainty.
A threshold calibrated in one window cannot be applied to a larger
search without accounting for the additional trials. A physically
calibrated fluence threshold requires telescope SEFD, polarization
and instrumental response information.

The reusable functions in `frb_hough.sensitivity` provide independent
`noise_maxima`, a finite-sample `empirical_threshold`, `injection_trials`
and a Wilson interval via `efficiency`. Use distinct seed sequences for null
and signal trials. Choose the pulse population and amplitudes externally.

For example, after the notebook has defined the grid and configuration:

```python
from frb_hough.sensitivity import noise_maxima, empirical_threshold, injection_trials, efficiency

# The threshold includes the trials factor of the full fixed-window search.
null = noise_maxima(grid, config, seeds=range(1000))
threshold = empirical_threshold(null, false_alarm=0.01)

# Draw a population whose tracks cross the fixed search epoch.
rng = np.random.default_rng(12345)
pulses = []
for dm in rng.uniform(config.dm_min, config.dm_max, 200):
    sweep = KDM_HZ * dm * (grid.freqs_hz[0]**-2 - grid.freqs_hz[-1]**-2)
    arrival = (grid.duration_s - sweep)/2 + rng.uniform(-sweep/4, sweep/4)
    pulses.append(Pulse(float(dm), float(arrival), width_s=20e-6))

for snr in (5, 10, 20, 40, 80):
    rows = injection_trials(
        grid, config, pulses, seeds=range(10000, 10200),
        target_snr=snr, cr_threshold=threshold,
        dm_tolerance=10., time_tolerance_s=3*grid.dt_s,
    )
    print(snr, efficiency(rows))
```

The example uses common random noise across amplitudes to reduce fluctuations
when comparing efficiency levels; it does not reuse the threshold-calibration
noise. Adjust tolerances and population to the intended search, and report the
dependence on these choices.
