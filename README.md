# frb-hough

Search for fast radio bursts (FRBs) in dynamic spectra using the Generalized
Frequency Hough transform (GFH), with numerical accumulation provided by
[pyhough](https://github.com/andrew-l-miller/pyhough).

This project contains a targeted recovery pipeline for the published FRB 121102
bursts, plus an array-level search that does not require catalogued burst
parameters. It is research software; real-data validation of the updated
statistics and grid is still required.

## Install

Clone the repository and install it in your Python environment (Python 3.10+):

```bash
git clone https://github.com/andrew-l-miller/frb-hough.git
cd frb-hough
python -m pip install -e '.[filterbank,test]'
```

Use `.[filterbank]` for SIGPROC .fil/HDF5 reading with blimpy, or omit the
extras for an array-based search. The package depends on pyhough>=0.2.5.
PyPI publication of frb-hough is not yet assumed.

## How the search works

For cold-plasma dispersion, the arrival time at frequency f is

`t(f) = t_ref + K_DM DM (f^-2 - f_ref^-2)`,

with K_DM = 4.148808e15 s Hz² per pc cm^-3. Set x = f^-2 and
k = 1/(2 K_DM DM). Then x(t) = x0 + 2 k (t - t_epoch).
GFH accumulates along these straight tracks using a nonuniform x grid.

1. Read or provide a frequency × time intensity array.
2. For targeted recovery, crop around the R1/paper locator; optionally average frequency or time bins.
3. Standardize intensities using the global mean and standard deviation.
4. Construct a peakmap (frequency-local maxima above a threshold).
5. Build GFH x and k grids; the k range is bounded by the configured DM range.
6. Accumulate either peak counts or experimental full standardized intensity.
7. Standardize each map cell using its estimated noise mean and variance.
8. Rank global finite cells by CR using pyhough; default budget is 1% of map pixels (minimum three, subject to available finite cells).
9. For targeted analysis, compare selected candidates to the two timing references and retain the largest-CR coincident candidate.

### No observational data required: synthetic example

```python
import numpy as np
from frb_hough import Config, search_spectrum
from frb_hough.utils import KDM_HZ, k_to_DM

f = np.linspace(1.2e9, 1.7e9, 96)
t = np.arange(0, 1, .002)
dm = 300.
arrival = .2 + KDM_HZ * dm * (f**-2 - f[-1]**-2)
dyn = np.random.default_rng(4).normal(size=(len(f), len(t)))
dyn += 8 * np.exp(-.5 * ((t[None, :] - arrival[:, None]) / .003)**2)

# The search does not receive the injected DM or arrival time.
config = Config(dm_min=150, dm_max=600, statistic="peaks")
result = search_spectrum(dyn, t / 86400, f, config, epoch_mjd=.4 / 86400)
best = result["cand"][:, 0]
print("DM:", k_to_DM(best[3]), "CR:", best[5])
```

An interactive version is in [tutorials/synthetic_frb.ipynb](tutorials/synthetic_frb.ipynb) (after merging, [open in Colab](https://colab.research.google.com/github/andrew-l-miller/frb-hough/blob/main/tutorials/synthetic_frb.ipynb)).

All times passed into GFH are in days (MJD for real data). For real data use
strictly increasing uniformly spaced frequencies in Hz and a finite array.
The selected epoch must intersect the burst track in the band; a long blind
search needs overlapping observation windows and a subsequent event-clustering
and false-alarm calibration step. This example is not a complete survey pipeline.

## FRB 121102 batch recovery

Organize your data outside the repository:

```text
frb121102_lovell/
  R1_filelist.txt
  filterbanks/
    ... .fil files ...
```

```bash
frb-hough --data-dir /path/to/frb121102_lovell --catalogue-only
frb-hough --data-dir /path/to/frb121102_lovell --limit 1 --no-plots
frb-hough --data-dir /path/to/frb121102_lovell
frb-hough --data-dir /path/to/frb121102_lovell --statistic intensity --output-dir results/intensity
```

Existing results are resumed by burst ID (errors are retried); use a new output
directory or `--restart` if changing settings. The old
`python run_all_frbs.py` entry point still works after installation.

```python
from frb_hough import Config, analyze_frb

result, diagnostic = analyze_frb(
    fil_path="/path/to/burst.fil",
    r1_offset_s=49.813,
    paper_mjd=57473.846689,
    paper_dm=559.5,
    config=Config(),
    return_diagnostics=True,
)
```

Targeted recovery pairs R1 occurrences with Table 2 by chronological order;
verify the associations before scientific use. Repeated filenames are allowed.
The default paper reference is 1712 MHz, configurable via Config. Confirm this
against the original filterbank metadata and catalogue definition; the author
reports top-of-band topocentric times. The R1 offset is a pulse-start locator,
not necessarily the same quantity as the published arrival timestamp.

The crop uses the paper locator if the R1 discrepancy exceeds 0.1 s, otherwise
R1. The reference epoch is 15% of the selected peak-time span (legacy targeted
mode). The coincidence rule tests either R1 ±0.5 ms or paper ±43.2 ms
(half the precision of a 6-decimal MJD), plus a 3-bin radius in x,k.
These are configurable matching conventions, not measured timing errors.

## Compare statistics

```bash
python tutorials/compare_statistics.py --trials 100 --seed 12345
```

This toy benchmark uses independent Gaussian intensity pixels and calibrates
a separate noise-map-maximum threshold for each statistic. Count valid
recoveries at the same nominal map-wide false-alarm probability.

**Peak counting:** empirical per-time peak occupancy, independent Bernoulli
variance approximation. **Full intensity:** sum standardized intensities,
divide by square root of the number of contributing pixels. This uses pyhough's
dense accumulation but does not use its exponential-noise CR or Gamma tail.
Real filterbank correlations, RFI, bandpass and data-estimated normalization
require empirical calibration. Neither statistic's CR is a map-wide p-value.

## Tests and development

```bash
python -m pytest -ra
python -m build
```

See [compatibility audit](docs/compatibility_audit.md) for changes and open
science issues. The original notebook is retained as a baseline; numerical
results should be re-run after changes before interpreting differences.
