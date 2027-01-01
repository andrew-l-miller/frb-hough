"""Idealized channelized radio noise and chirp-limited FFT resolution.

Complex, white Gaussian voltages; non-overlapping rectangular FFTs; ideal
frequency channels; independent polarizations and incoherent averages.
No RFI, bandpass, digitization, PFB leakage or real-telescope calibration.
"""
from dataclasses import dataclass
import numpy as np
from scipy.stats import gamma

from .utils import abs_fdot


@dataclass(frozen=True)
class FilterbankGrid:
    """Critical-sampling grid. Frequencies/ times are bin centers (Hz, s)."""

    freq_lo_hz: float
    freq_hi_hz: float
    nchan: int
    ntime: int
    n_avg: int = 1

    def __post_init__(self):
        if not (np.isfinite(self.freq_lo_hz) and np.isfinite(self.freq_hi_hz)
                and 0 < self.freq_lo_hz < self.freq_hi_hz):
            raise ValueError("Require positive increasing band edges in Hz.")
        for name, minimum in (("nchan", 3), ("ntime", 3), ("n_avg", 1)):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")

    @property
    def bandwidth_hz(self):
        return self.freq_hi_hz - self.freq_lo_hz

    @property
    def df_hz(self):
        return self.bandwidth_hz / self.nchan

    @property
    def tfft_s(self):
        return 1 / self.df_hz

    @property
    def dt_s(self):
        return self.n_avg * self.tfft_s

    @property
    def duration_s(self):
        return self.ntime * self.dt_s

    @property
    def freqs_hz(self):
        return self.freq_lo_hz + (np.arange(self.nchan) + .5) * self.df_hz

    @property
    def times_s(self):
        return (np.arange(self.ntime) + .5) * self.dt_s

    @property
    def shape(self):
        return self.nchan, self.ntime


def chirp_limited_tfft(freq_hz, dm, n_avg=1):
    """Largest TFFT for drift <= one bin during n_avg consecutive FFTs."""
    if not isinstance(n_avg, (int, np.integer)) or n_avg < 1:
        raise ValueError("n_avg must be a positive integer.")
    f, dm = np.asarray(freq_hz, float), np.asarray(dm, float)
    if np.any(~np.isfinite(f)) or np.any(f <= 0) or np.any(~np.isfinite(dm)) or np.any(dm <= 0):
        raise ValueError("Frequency and DM must be finite and positive.")
    return 1 / np.sqrt(n_avg * abs_fdot(f, dm))


def choose_fft_grid(freq_lo_hz, freq_hi_hz, dm_min, duration_s, *,
                    n_avg=1, power_of_two=False, max_pixels=4_000_000):
    """Choose the largest integer complex FFT size respecting the drift bound.

    The fastest cold-plasma sweep is at the high band edge and minimum search
    DM. Round down, never up. The observation is rounded up to whole samples.
    For a complex baseband sample rate B, N = floor(B * TFFT_limit).
    """
    if not 0 < freq_lo_hz < freq_hi_hz or not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Require increasing positive band edges and duration.")
    limit = float(chirp_limited_tfft(freq_hi_hz, dm_min, n_avg))
    nchan = int(np.floor((freq_hi_hz - freq_lo_hz) * limit))
    if nchan < 3:
        raise ValueError("Band too narrow to provide at least three independent FFT bins.")
    if power_of_two:
        nchan = 2**(nchan.bit_length() - 1)
        if nchan < 3:
            raise ValueError("Band too narrow for a power-of-two grid with >=3 bins.")
    dt = n_avg * nchan / (freq_hi_hz - freq_lo_hz)
    ntime = int(np.ceil(duration_s / dt))
    grid = FilterbankGrid(freq_lo_hz, freq_hi_hz, nchan, ntime, n_avg)
    if nchan * ntime > max_pixels:
        raise MemoryError(f"Grid has {nchan * ntime:,} pixels, exceeding max_pixels={max_pixels:,}. "
                          "Use a smaller band/window or explicitly increase the budget.")
    return grid


def _nlooks(grid, n_pol):
    if not isinstance(n_pol, (int, np.integer)) or n_pol < 1:
        raise ValueError("n_pol must be a positive integer.")
    return n_pol * grid.n_avg


def simulate_noise(grid, *, n_pol=2, mean_power=1., seed=None):
    """Draw independent Gamma-distributed detected power.

    Equivalent in distribution to averaging n_pol*n_avg independent
    exponential FFT powers. Mean power is an arbitrary positive intensity
    scale, not a calibrated telescope SEFD.
    """
    looks = _nlooks(grid, n_pol)
    if not np.isfinite(mean_power) or mean_power <= 0:
        raise ValueError("mean_power must be finite and positive.")
    return np.random.default_rng(seed).gamma(looks, mean_power / looks, size=grid.shape)


def simulate_fft_noise(grid, *, n_pol=2, mean_power=1., seed=None, block_times=32):
    """Generate actual complex white voltages, FFT, detect and average.

    Returns the same (frequency, time) power convention as simulate_noise.
    Uses chunks in time so voltage arrays do not dominate memory use.
    Each voltage sample has expected |v|² = mean_power; FFT is unitary.
    """
    _nlooks(grid, n_pol)
    if not np.isfinite(mean_power) or mean_power <= 0 or not isinstance(block_times, int) or block_times < 1:
        raise ValueError("Invalid mean_power or block_times.")
    rng = np.random.default_rng(seed)
    out = np.empty(grid.shape, dtype=float)
    for start in range(0, grid.ntime, block_times):
        stop = min(start + block_times, grid.ntime)
        shape = (n_pol, stop-start, grid.n_avg, grid.nchan)
        voltage = np.sqrt(mean_power / 2) * (rng.standard_normal(shape) + 1j*rng.standard_normal(shape))
        fft = np.fft.fftshift(np.fft.fft(voltage, axis=-1, norm="ortho"), axes=-1)
        out[:, start:stop] = (np.abs(fft)**2).mean(axis=(0, 2)).T
    return out


def noise_properties(noise, grid, *, n_pol=2, mean_power=1., threshold=1.5):
    """Empirical raw moments, neighbor correlations and ideal peak probability."""
    looks = _nlooks(grid, n_pol)
    a = np.asarray(noise, float)
    if a.shape != grid.shape or not np.all(np.isfinite(a)):
        raise ValueError("Noise must be finite with grid.shape.")
    if not np.isfinite(mean_power) or mean_power <= 0 or not np.isfinite(threshold):
        raise ValueError("Invalid noise mean or threshold.")
    sigma = mean_power / np.sqrt(looks)
    z = (a - mean_power) / sigma
    zmid = z[1:-1]
    peaks = (zmid > threshold) & (zmid > z[:-2]) & (zmid > z[2:])
    cdf = gamma.cdf(mean_power + threshold*sigma, a=looks, scale=mean_power/looks)
    return {
        "mean": float(a.mean()), "expected_mean": mean_power,
        "variance": float(a.var()), "expected_variance": sigma**2,
        "frequency_correlation": float(np.corrcoef(z[:-1].ravel(), z[1:].ravel())[0,1]),
        "time_correlation": float(np.corrcoef(z[:,:-1].ravel(), z[:,1:].ravel())[0,1]),
        "peak_probability": float(peaks.mean()),
        "expected_peak_probability": float((1 - cdf**3)/3),
    }
