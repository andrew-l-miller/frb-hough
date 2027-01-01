# frb-hough

[![PyPI](https://img.shields.io/pypi/v/frb-hough?include_prereleases=true)](https://pypi.org/project/frb-hough/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Search for fast radio bursts (FRBs) in dynamic spectra using the Generalized
Frequency Hough transform (GFH), with numerical accumulation provided by
[pyhough](https://github.com/andrew-l-miller/pyhough).

FRB-Hough provides a targeted recovery pipeline for the published bursts from
FRB 121102, and an array-level search that does not require catalogue burst
parameters. It is alpha research software; the updated statistics and template
grid still require real-data validation.

## Start here: recover a real FRB

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andrew-l-miller/frb-hough/blob/main/tutorials/recover_frb_24.ipynb)

Open [Recover FRB 121102 burst 24, step by step](tutorials/recover_frb_24.ipynb)
in Colab and select **Runtime → Run all**. No manual installation or data
download is required in Colab.

The tutorial uses a real observation from the Lovell telescope (published DM:
565.6 pc cm⁻³; S/N: 94). Follow the recovery from the raw filterbank to the
Hough map, critical ratio, recovered DM and arrival time, and dedispersed pulse.
Each step explains the mathematics and shows the actual pyhough function calls.

- **Colab:** installs the FRB-Hough package from PyPI automatically.
- **Local Jupyter or VS Code:** install the package once in your selected kernel
  (see below), then run the same notebook. It does not change your environment.
- **Data:** on the first run, downloads the [157.5 MB filterbank](https://github.com/andrew-l-miller/frb-hough/releases/download/tutorial-data-v1/frb121102-burst24.fil)
  into `data/57798_73718_J0532+3305_000027.fil` relative to the working
  directory. Subsequent runs reuse the file. There is no need to download
  the full 4.1 GB archive.

The filterbank is redistributed unchanged (only the asset name is changed)
from [Rajwade et al.'s original Lovell telescope dataset](https://doi.org/10.5281/zenodo.3974768),
licensed CC BY 4.0. Please cite the original dataset when using the data.

This tutorial is a targeted recovery of a known burst, not a blind search or a
calibrated sensitivity measurement.

## Simulate and recover an injected FRB

The [simulation and recovery notebook](tutorials/simulate_and_recover_frb.ipynb)
validates ideal radio-detector noise, selects a chirp-limited FFT resolution,
injects a dispersed pulse using [Simpulse](https://github.com/kmsmith137/simpulse),
and runs the same array-level GFH search used for real data. No filterbank
download is needed. Start with the [student installation guide](docs/install_simpulse.md),
then see [simulation conventions and sensitivity studies](docs/simulation.md)
for the noise and injection models and their limitations.

## Install

Use an isolated Python environment (Python 3.10+). For the tutorial and real
SIGPROC filterbank/HDF5 files, install from [PyPI](https://pypi.org/project/frb-hough/):

```bash
python -m pip install --pre 'frb-hough[filterbank]'
```

The `--pre` flag allows the current alpha releases. The `filterbank` extra
installs blimpy. If you only need array-based searches, use
`python -m pip install --pre frb-hough` instead. FRB-Hough depends on
pyhough>=0.2.5.

For local notebooks, install and register the kernel if necessary:

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name frb-hough --display-name 'Python (frb-hough)'
```

Select this kernel in Jupyter or VS Code.

### Development installation

```bash
git clone https://github.com/andrew-l-miller/frb-hough.git
cd frb-hough
conda create -n frb-hough python=3.12 -y
conda activate frb-hough
python -m pip install -e '.[filterbank,test]'
python -m pytest -q
```

On Intel Macs, if pip tries to build llvmlite from source, install the compiled
Numba/llvmlite packages in the Conda environment first:

```bash
conda install numba llvmlite -y
python -m pip install --only-binary=llvmlite -e '.[filterbank,test]'
python -m pip check
```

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

### Follow the actual numerical functions

| Stage | Function used in the burst-24 tutorial |
| --- | --- |
| Load observed filterbank | `blimpy.waterfall.Waterfall` |
| Select local maxima | `pyhough.pm.make_peakmap_from_spectrogram` |
| Set up the Hough grid | `pyhough.gfh.make_hm_job_struct` |
| Accumulate peak counts | `pyhough.gfh.LongT_GENERALIZED_fasthough_nonuni` |
| Estimate per-time peak probability | `pyhough.pm.calc_p0_empirical` |
| Expected noise counts and variance | `pyhough.gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids` |
| Compute the critical ratio | `pyhough.cand_sel.critical_ratio` |
| Rank candidate templates | `pyhough.cand_sel.select_cands_global` |

The notebook then converts candidate coordinates back into DM and arrival time, redraws the Hough cells in physical coordinates, compares the candidate against the two catalogue timing conventions, overlays the recovered track on the observed data, and dedisperses using the recovered DM.

### No observational data required: numerical smoke test

The example below is only a functional check of the array-level interface, not a realistic FRB sensitivity study.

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

All times passed into GFH are in days (MJD for real data). For real data use
strictly increasing uniformly spaced frequencies in Hz and a finite array.
The selected epoch must intersect the burst track in the band; a long blind
search needs overlapping observation windows and a subsequent event-clustering
and false-alarm calibration step. This example is not a complete survey pipeline.

## FRB 121102 batch recovery

Unlike the tutorial, the batch pipeline needs the full [original Zenodo dataset](https://doi.org/10.5281/zenodo.3974768).
Download `R1_filelist.txt` and `R1_Lovell_files.tar` (4.1 GB), extract the
filterbank files, and organize them outside the repository:

```text
frb121102_lovell/
  R1_filelist.txt
  filterbanks/
    ... .fil files ...
```

The CLI reads headers for all filterbanks listed in `R1_filelist.txt` to build
the catalogue before analysing individual bursts. Even `--catalogue-only` and
`--limit 1` therefore require all listed filterbanks. The latter processes only
the first remaining catalogue entry, not necessarily burst 24.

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

## Detection statistics

**Peak counting:** empirical per-time peak occupancy, independent Bernoulli
variance approximation. **Full intensity:** sum standardized intensities,
divide by square root of the number of contributing pixels. This uses pyhough's
dense accumulation but does not use its exponential-noise CR or Gamma tail.
Real filterbank correlations, RFI, bandpass and data-estimated normalization
require empirical calibration. Neither statistic's CR is a map-wide p-value.
Sensitivity comparisons are deferred until realistic simulated pulses (e.g.
[simpulse](https://github.com/kmsmith137/simpulse)) or injections into real
filterbank noise are available.

## Tests and development

```bash
python -m pytest -ra
python -m build
```

For maintainers, see [RELEASING.md](RELEASING.md) for the automated GitHub
Actions and PyPI release workflow. For software and scientific limitations,
see the [compatibility audit](docs/compatibility_audit.md). The original notebook is retained as a baseline; numerical
results should be re-run after changes before interpreting differences.
