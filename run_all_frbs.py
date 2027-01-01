"""Compatibility entry point; prefer the frb-hough command."""
from frb_hough.cli import main, build_catalogue, read_r1_filelist

if __name__ == "__main__":
    main()
