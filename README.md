# FRB 121102: BinaryGFH batch analysis

This is a readable, batch-ready refactoring of **`pyhough_FRB_BinaryGFHv2(4).ipynb`** and the **updated `frb_utils(1).py`**.

The existing numerical routines in `pyhough` are used directly, including **`cand_sel.select_cands_auto`**. There is no copied candidate-selection implementation.

## Files

- `frb_utils.py`: the **user-supplied** updated helper module, unchanged.
- `frb_pipeline.py`: commented, numbered analysis stages; `Config` and `analyze_frb`.
- `run_all_frbs.py`: build burst-to-paper associations and run the batch.
- `paper_table2.csv`: 32 MJD/DM entries from Rajwade et al. (2020), Table 2. **Verify catalogue values and associations before scientific use.**

## Analysis stages

1. Read filterbank and original frequency channels.
2. Crop the requested frequency band and a window around the R1 pulse locator.
3. Choose chirp-limited/native/manual frequency resolution and rebin.
4. Define a burst-specific epoch at the *published* dispersion track's crossing of the analysis-band midpoint.
5. Normalize the dynamic spectrum and make the `pyhough.pm` peakmap.
6. Construct the nonuniform `k` grid and run `LongT_GENERALIZED_fasthough_nonuni`.
7. Calculate empirical noise expectations with `gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids` and form CR.
8. Convert the paper's 1712 MHz MJD/DM to the expected `(x0,k)` at the same epoch.
9. Run `cand_sel.select_cands_auto` with a **1%-of-map candidate budget** (strip-wise selection; not a global top-1% percentile cut).
10. Compute candidate-local `(x0,k)` bin distances; select **maximum CR within 3 bins**. If none is coincident, report `found=False`.
11. Save recovered DM, arrival time at 1712 MHz, CR, `(x0,k)` bin offsets, and separately `(tref,DM)` local-bin offsets.

## Time and frequency conventions

- `R1_filelist.txt`: approximate **pulse-start locator** at the highest *original* filterbank channel; used for cropping and burst association, **not** as the fitted paper arrival time.
- Paper arrival MJD: topocentric at **1712 MHz**; use with the individual paper DM to compute the expected Hough parameters.
- The epoch is computed separately for each burst and used consistently in the Hough transform and the parameter conversion.
- The reported `(tref,DM)` bin distances are **separate diagnostics**, not a new combined coincidence metric.

**Methodological note:** The epoch is chosen using the published track. This is suitable for targeted recovery/validation, but it is not a fully blind search. For a blind analysis, choose an epoch independent of the paper's burst parameters.

## Run

Use the same environment as your working notebook (`pyhough`, `blimpy`, `numpy`, `scipy`, `pandas`, `numba`). Put `R1_filelist.txt` in the data directory and `.fil` files under `filterbanks/`.

```bash
python run_all_frbs.py --data-dir /path/to/frb121102_lovell --catalogue-only
python run_all_frbs.py --data-dir /path/to/frb121102_lovell --limit 1
python run_all_frbs.py --data-dir /path/to/frb121102_lovell
```

The batch creates `results/frb_catalogue.csv` and `results/frb_results.csv`, writing the latter after each burst and recording per-burst exceptions.

To adjust settings, edit `Config` in `frb_pipeline.py`. Defaults: `DM_MIN=100`, `DM_MAX=1000`, threshold `1.5`, chirp-limited frequency rebinning, no additional time rebinning, and an analysis window from **0.1 s before to 2 s after** the R1 pulse locator. **The cropped window is a deliberate batch default and differs from the notebook's full-file time selection.**

## Single-burst diagnostics in Python

```python
from frb_pipeline import Config, analyze_frb

result, diagnostic = analyze_frb(
    fil_path="/path/to/burst.fil",
    r1_offset_s=49.813,
    paper_mjd=57473.846689,
    paper_dm=559.5,
    config=Config(),
    return_diagnostics=True,
)

print(result)
# diagnostic["CR"], diagnostic["hmap"], diagnostic["cand"]
```

## Before scientific use

1. Inspect `frb_catalogue.csv` and the matching residuals; repeated filterbank filenames are legitimate distinct burst occurrences.
2. Reproduce one known burst and compare CR/DM/arrival time with the notebook **using the same time window and epoch**.
3. Verify the `pyhough.cand_sel` candidate-row layout used for `x0`, `k`, `CR`, `dx`, and `dk` against the installed `pyhough` version.
4. The code is syntax-checked, **not executed on all filterbanks** in this environment.
