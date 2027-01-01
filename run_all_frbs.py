"""Build verified burst-to-filterbank associations and run BinaryGFH on 32 FRBs.

Usage:
  python run_all_frbs.py --data-dir /path/to/frb121102_lovell --catalogue-only
  python run_all_frbs.py --data-dir /path/to/frb121102_lovell --limit 1
  python run_all_frbs.py --data-dir /path/to/frb121102_lovell
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from blimpy.waterfall import Waterfall
from frb_pipeline import Config, analyze_frb
from frb_utils import KDM_HZ, plot_frb_recovery,plot_cr_vs_snr


def read_r1_filelist(path):
    """Read each burst occurrence; repeated filenames are allowed."""

    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                rows.append(dict(filename=Path(parts[0]).name,
                                 r1_offset_s=float(parts[1])))
            except ValueError:
                continue
    if len(rows) != 32:
        raise ValueError(f"Expected 32 R1 entries, got {len(rows)}")
    return pd.DataFrame(rows)



def build_catalogue(data_dir, paper_table, output, max_offset_s=1.0):
    """
    Pair R1_filelist entries with Table 2 bursts by chronological order.

    No optimization or automatic reassignment.
    Timing differences are diagnostics, not rejection criteria.
    """

    data_dir = Path(data_dir)
    output = Path(output)

    # Read the two lists.
    r1 = read_r1_filelist(data_dir / "R1_filelist.txt")
    paper = pd.read_csv(paper_table)

    # Each R1 entry corresponds to one published burst.
    if len(r1) != len(paper):
        raise ValueError(
            f"Different numbers of bursts: "
            f"R1={len(r1)}, paper={len(paper)}"
        )

    # Read filterbank metadata using the existing header-reading
    # helper from your original function.
    # This step must populate:
    #   file_path, file_ref_hz, r1_mjd_file_ref
    #
    # Keep the original code that constructs those columns here.

    # Sort both catalogues by their absolute arrival times.

    # Read the start time and highest frequency from each filterbank.
    # Repeated filenames are read only once.
    file_info = {}

    for filename in r1["filename"].unique():

        file_path = data_dir / 'filterbanks' /filename

        wf = Waterfall(str(file_path), load_data=False)

        tstart = float(wf.header["tstart"])
        fch1 = float(wf.header["fch1"])
        foff = float(wf.header["foff"])
        nchans = int(wf.header["nchans"])

        # Highest original frequency channel, in Hz.
        fmax_hz = max(fch1, fch1 + (nchans - 1) * foff) * 1e6

        file_info[filename] = (tstart, fmax_hz)

    # Add the header information to each R1 entry.
    r1["file_path"] = r1["filename"].apply(
    lambda filename: str(data_dir / "filterbanks" / filename)
    )

    r1["file_ref_hz"] = r1["filename"].apply(
        lambda filename: file_info[filename][1]
    )

    r1["r1_mjd_file_ref"] = r1.apply(
        lambda row: (
            file_info[row["filename"]][0]
            + row["r1_offset_s"] / 86400.0
        ),
        axis=1
)

    
    r1 = r1.sort_values("r1_mjd_file_ref").reset_index(drop=True)
    paper = paper.sort_values("paper_mjd").reset_index(drop=True)

    # Pair the rows directly, without a matching algorithm.
    assigned = r1.copy()

    for column in ["burst_id", "paper_mjd", "paper_dm"]:
        assigned[column] = paper[column].to_numpy()

    # Difference between R1 pulse-start and published arrival time.
    assigned["match_offset_s"] = (
        86400.0
        * abs(assigned["r1_mjd_file_ref"] - assigned["paper_mjd"])
    )

    # Save the catalogue.
    output.parent.mkdir(parents=True, exist_ok=True)
    assigned.to_csv(output, index=False, float_format="%.12g")

    # Report discrepancies, but do not stop the analysis.
    suspicious = assigned[
        assigned["match_offset_s"] > max_offset_s
    ]

    if not suspicious.empty:
        print("WARNING: Large timing differences:")
        print(
            suspicious[
                ["burst_id", "filename", "match_offset_s"]
            ].to_string(index=False)
        )

    print(f"Catalogue saved: {output}")
    print(f"Number of bursts: {len(assigned)}")

    return assigned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--paper-table', type=Path,
                        default=Path(__file__).with_name('paper_table2.csv'))
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).with_name('results'))
    parser.add_argument('--catalogue-only', action='store_true')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--match-tolerance-s', type=float, default=2.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    catalogue = build_catalogue(args.data_dir, args.paper_table,
                                args.output_dir / 'frb_catalogue.csv',
                                max_offset_s=args.match_tolerance_s)
    if args.catalogue_only:
        return
    # 4. Run the same analysis for each matched burst.
    config = Config()
    results_path = args.output_dir / 'frb_results.csv'
    

    rows = (
        pd.read_csv(results_path).to_dict("records")
        if results_path.exists() else []
    )

    completed = {r["burst_id"] for r in rows}

    catalogue = catalogue[
        ~catalogue["burst_id"].isin(completed)
    ]

    if args.limit is not None:
        catalogue = catalogue.head(args.limit)
    for r in catalogue.itertuples():
        print(f'[{r.burst_id:02d}] {r.filename}', flush=True)
        try:
            result, _ = analyze_frb(r.file_path, r.r1_offset_s,
                                    r.paper_mjd, r.paper_dm, config)
            result['burst_id'] = int(r.burst_id)
            result['match_offset_s'] = float(r.match_offset_s)
            print(f'    {result["status"]}: CR={result.get("recovered_cr", np.nan):.2f}, '
                  f'd={result.get("dist_hough_bins", np.nan):.2f}')
        except Exception as exc:
            result = dict(burst_id=int(r.burst_id), filename=r.filename,
                          paper_mjd=r.paper_mjd, paper_dm=r.paper_dm,
                          status='error', found=False,
                          error=f'{type(exc).__name__}: {exc}')
            print(f'    ERROR: {result["error"]}')
        rows.append(result)
        pd.DataFrame(rows).to_csv(results_path, index=False)
    print(f'Wrote {results_path}')
    plot_frb_recovery(
        csv_path=results_path,
        output_path=args.output_dir / "frb_parameter_recovery.pdf",
        radius=3.0,
        show=True,
    )
    plot_cr_vs_snr(
        csv_path=results_path,
        paper_table=args.paper_table,
        output_path=args.output_dir / "frb_cr_vs_snr.pdf",
    )



if __name__ == "__main__":
    import sys

    sys.argv = [
        sys.argv[0],
        "--data-dir",
        "/Users/andrewmiller/Desktop/China/FRBs/frb121102_lovell",
    ]

    main()


# if __name__ == "__main__":
#     import sys

#     sys.argv = [
#         sys.argv[0],
#         "--data-dir",
#         "/Users/andrewmiller/Desktop/China/FRBs/frb121102_lovell",
#         "--limit",
#         "1",
#     ]

#     main()
    