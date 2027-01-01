"""Simpulse-backed FRB intensity injections and a zero-scattering reference."""
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

from .utils import KDM_HZ


@dataclass(frozen=True)
class Pulse:
    dm: float
    arrival_s: float  # Arrival at highest channel center (not infinity).
    width_s: float    # Intrinsic Gaussian sigma, not FWHM.
    scattering_ms: float = 0.  # Scattering timescale at 1 GHz.
    spectral_index: float = 0.

    def __post_init__(self):
        vals = (self.dm, self.arrival_s, self.width_s, self.scattering_ms, self.spectral_index)
        if not np.all(np.isfinite(vals)) or self.dm <= 0 or self.width_s <= 0 or self.scattering_ms < 0:
            raise ValueError("Require positive DM/width, nonnegative scattering, finite parameters.")
        if abs(self.spectral_index) > 20:
            raise ValueError("Spectral index outside supported Simpulse range.")


def render_pulse(grid, pulse, *, fluence=1., backend="simpulse", pulse_nt=1024,
                 allow_truncated=False):
    """Expected mean excess power for an FRB on the exact grid.

    fluence = integrated intensity at the band center (intensity units * s).
    The default backend is the external Simpulse C++/Python library. Its finite
    channel dispersion smearing and scattering are retained. The explicit
    reference backend independently integrates a Gaussian over time bins and
    frequency subchannels and supports zero scattering only.
    """
    if not np.isfinite(fluence) or fluence < 0:
        raise ValueError("fluence must be nonnegative and finite.")
    if backend == "simpulse":
        try:
            import simpulse
        except ImportError as exc:
            raise ImportError("Install Simpulse from https://github.com/kmsmith137/simpulse "
                              "(see docs/simulation.md). For an independent zero-scattering "
                              "check only, explicitly use backend='reference'.") from exc
        if not isinstance(pulse_nt, (int, np.integer)) or pulse_nt < 64:
            raise ValueError("pulse_nt must be an integer >=64.")
        # Use Simpulse's dispersion constant for its own time convention.
        t_inf = pulse.arrival_s - simpulse.dispersion_delay(pulse.dm, grid.freqs_hz[-1]/1e6)
        model = simpulse.single_pulse(
            nt=pulse_nt, nfreq=grid.nchan, freq_lo_MHz=grid.freq_lo_hz/1e6,
            freq_hi_MHz=grid.freq_hi_hz/1e6, dm=pulse.dm, sm=pulse.scattering_ms,
            intrinsic_width=pulse.width_s, fluence=fluence,
            spectral_index=pulse.spectral_index, undispersed_arrival_time=t_inf)
        earliest, latest = model.get_endpoints()
        if not allow_truncated and (earliest < 0 or latest > grid.duration_s):
            raise ValueError("Simpulse pulse support falls outside the observation; enlarge the window.")
        template = np.zeros(grid.shape, dtype=np.float64, order="C")
        model.add_to_timestream(template, 0., grid.duration_s)
    elif backend == "reference":
        if pulse.scattering_ms != 0:
            raise ValueError("Reference backend supports zero scattering only; use Simpulse.")
        ref = grid.freqs_hz[-1]
        earliest = pulse.arrival_s + KDM_HZ*pulse.dm*(grid.freq_hi_hz**-2-ref**-2) - 5*pulse.width_s
        latest = pulse.arrival_s + KDM_HZ*pulse.dm*(grid.freq_lo_hz**-2-ref**-2) + 5*pulse.width_s
        if not allow_truncated and (earliest < 0 or latest > grid.duration_s):
            raise ValueError("Reference pulse falls outside the observation; enlarge the window.")
        nodes, weights = leggauss(16)
        edges = np.arange(grid.ntime + 1) * grid.dt_s
        template = np.zeros(grid.shape)
        band_center = (grid.freq_lo_hz + grid.freq_hi_hz)/2
        for node, weight in zip(nodes, weights):
            f = grid.freqs_hz + node * grid.df_hz/2
            arrival = pulse.arrival_s + KDM_HZ*pulse.dm*(f**-2-ref**-2)
            cdf = ndtr((edges[None,:]-arrival[:,None])/pulse.width_s)
            template += (weight/2 * (f/band_center)**pulse.spectral_index)[:,None]*np.diff(cdf, axis=1)
        template *= fluence/grid.dt_s
    else:
        raise ValueError("backend must be 'simpulse' or 'reference'.")
    if not np.all(np.isfinite(template)) or np.any(template < 0):
        raise RuntimeError("Pulse renderer returned invalid excess power.")
    return template


def inject_pulse(noise, grid, pulse, *, n_pol=2, mean_power=1., fluence=None,
                 target_snr=None, backend="simpulse", mode="radiometer",
                 allow_truncated=False):
    """Return (injected_data, expected_signal, metadata) without mutating noise.

    Choose exactly one of fluence or target_snr. The latter denotes the ideal
    known-template weak-signal SNR sqrt(sum((signal/sigma_noise)^2)), not GFH CR
    or measured dedispersed SNR. The radiometer mode multiplies each unit-mean
    Gamma fluctuation by the new mean power, modeling signal self-noise.
    Additive mode keeps the original noise variance (weak-signal approximation).
    """
    if (fluence is None) == (target_snr is None):
        raise ValueError("Specify exactly one of fluence or target_snr.")
    if not isinstance(n_pol, (int, np.integer)) or n_pol < 1 or not np.isfinite(mean_power) or mean_power <= 0:
        raise ValueError("Invalid n_pol or mean_power.")
    noise = np.asarray(noise, float)
    if noise.shape != grid.shape or np.any(noise < 0) or not np.all(np.isfinite(noise)):
        raise ValueError("Noise must be finite, nonnegative detected power on grid.shape.")
    sigma = mean_power / np.sqrt(n_pol * grid.n_avg)
    template = render_pulse(grid, pulse, backend=backend, allow_truncated=allow_truncated)
    snr_per_fluence = float(np.linalg.norm(template.ravel()/sigma))
    if snr_per_fluence <= 0:
        raise ValueError("No pulse power lies inside the observation.")
    if target_snr is not None:
        if not np.isfinite(target_snr) or target_snr < 0:
            raise ValueError("target_snr must be nonnegative and finite.")
        fluence = target_snr / snr_per_fluence
    if not np.isfinite(fluence) or fluence < 0:
        raise ValueError("fluence must be nonnegative and finite.")
    signal = template * fluence
    if mode == "radiometer":
        data = noise * (1 + signal / mean_power)
    elif mode == "additive":
        data = noise + signal
    else:
        raise ValueError("mode must be 'radiometer' or 'additive'.")
    return data, signal, {"fluence": float(fluence),
                          "ideal_snr": float(fluence*snr_per_fluence),
                          "backend": backend, "mode": mode}
