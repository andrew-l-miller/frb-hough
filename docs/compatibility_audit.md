# Compatibility and scientific audit

Reviewed original frb-hough main at `8382c52c8084aa15be1f5f942457ed5e1174c2fb`
against pyhough main at `220f91a3c303ccec9f6dc0ba8bd8c7d41a7b9851`
and packaged version 0.2.5.

## Changes in this pull request

- Use the existing compiled nonuniform GFH, not a duplicate implementation.
- Use pyhough's critical_ratio; invalid/zero-variance cells remain NaN.
- Global candidate selection takes a (x,k) map explicitly including square maps,
  skips invalid cells and preserves the current 17-row output layout.
- Peakmap excludes the two frequency edges by default. Both p0 denominator and
  expected-count eligible frequencies now exclude those same edges.
- The old grid generator used derivative bounds at opposite band ends to infer
  k bounds, expanding the requested DM range. The new grid uses bounded
  logarithmic k spacing no coarser than the original relative step; map size,
  candidate rankings and CRs can change.
- The original Config.n was exposed but conversion hard-coded f^-2 and the GFH
  sign convention is special-cased. Reject n != 3 pending a consistent
  generalized reference-frequency coefficient/sign implementation.
- Add a no-catalogue array-level search with fixed epoch and experimental
  all-intensity accumulation; maintain the targeted pipeline's old timing
  selection and candidate matching.
- CLI now honors arguments rather than overriding argv with a developer path.
  Package the catalogue, repair retry handling and record statistic with results.
- Guard against plotting missing columns when no burst was recovered and
  dedispersion delays longer than the time series.

## Science still to validate before a release

1. **Real-data regression:** run historical commit and this PR on the same 32
   bursts, windows, rebinnings, epoch and catalogue. Report CR, nearest grid
   location, recovery fraction and CR vs published S/N. The grid and p0 changes
   intentionally affect numerical results.
2. **Radio noise calibration:** local maxima are mutually exclusive for adjacent
   frequency pixels; empirical p0 and global normalization use the tested data.
   A binomial variance is an approximation. For full intensity, independence
   and unit variance are also approximations. Measure per-template and
   map-maximum distributions on off-burst data, including time/frequency
   correlations and RFI. A GW exponential-power Gamma distribution is not a
   justified null for these standardized radio intensities.
3. **Wide blind search:** epoch's x-grid covers only the observed frequency
   band. Scan overlapping windows/epochs, track partial-band occupancy,
   cluster candidates, use RFI masks and calibrate event-level false alarms
   after all trials. The targeted search using paper/R1 times is not blind.
4. **Time conventions:** confirm top-of-band vs 1712 MHz with observer and
   instrument headers; retain both R1 and paper associations separately.
   Their halfwidths describe matching conventions, not independent measured
   uncertainties. Avoid absolute MJD subtraction at very fine time resolution.
5. **Rebinning and FFT:** stored .fil samples already have channel/time
   resolution. The chirp-limited TFFT heuristic changes averaging, not the
   upstream FFT; preserve channel smearing and pulse-width information when
   selecting bins. Design a mismatch-controlled DM/arrival-time template grid,
   validate against conventional dedispersion and varying pulse widths.
6. **Generalized plasma law:** for t proportional to f^-alpha, x=f^-alpha and
   braking index n=alpha+1. A scan of alpha around 2 requires a reference
   frequency convention, consistent sign, dimensional k mapping, and
   multiple-testing correction. Do not vary n alone.
7. **Sensitivity:** compare both statistics at identical false-alarm rates on
   noise plus injected bursts, over DM, width, amplitude, spectral morphology
   and sampling. CR values across statistics are not directly comparable.
8. **Operational issues:** stream/crop long filterbanks without loading their
   full contents, implement durable run IDs with full config and input
   provenance, handle masked/NaN pixels and channel-dependent variance, add
   realistic filterbank I/O fixtures. Do not publish a PyPI release until
   these priorities have been assessed and the license chosen by the owner.

## Reproducible initial synthetic benchmark

`python tutorials/compare_statistics.py --trials 100 --seed 12345`, tested
with the published pyhough 0.2.5, 48 channels, 4 ms sampling, 6 ms Gaussian
pulse standard deviation, DM 300 and separate map-max thresholds trained on
100 noise realizations at nominal 5% FAP. In an independent sample:

| Pulse amplitude / noise pixel sigma | Peaks | Intensity |
| --- | ---: | ---: |
| 0 (noise-only exceedances) | 5/100 | 1/100 |
| 0.5 | 10/100 | 63/100 |
| 1 | 92/100 | 100/100 |
| 2 | 100/100 | 100/100 |

Map-maximum CR thresholds were 5.039 and 4.591 respectively. Actual FAPs
are uncertain and differ in this small sample, despite the same nominal
calibration target. These results are not sensitivity estimates for real
FRBs. Repeat with more calibration trials and real off-burst data.
