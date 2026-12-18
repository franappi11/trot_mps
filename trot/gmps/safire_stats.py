# Copied from safiretools.results.stats (Apache License 2.0, Copyright (c) 2021-2025 The Simons Foundation, Inc.): the
# error analysis SAFIRE applies to its back-propagated bins (optimal_rebinsize, rebinning_analysis, standard_error), so
# that plots_4x4_6x6_8x8.ipynb can reproduce safiretools' errors without safiretools in its environment. Unchanged,
# except that the stationarity test and the jackknife are left out.
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


# spreads up to this are taken for roundoff
_ROUNDOFF = 1e-9
# single-precision complex elements one batch of autocorrelation FFTs may hold, 128 MB
_FFT_CHUNK_ELEMENTS = 2**24


def optimal_rebinsize(samples, skip=0):
    """Choose the rebin size for `rebinning_analysis` from the series itself.

    A bin of size B misses a fraction ``(kappa**2 - 1)/(2*kappa*B)`` of the variance of the
    mean, as it does for an exponentially decaying autocorrelation with statistical
    inefficiency kappa, while m bins leave the variance itself uncertain by a relative
    ``2/(m - 1)``. The size with the smallest sum of the squared bias and that variance is
    taken, about ``B**3 = N*((kappa**2 - 1)/(2*kappa))**2``, so an uncorrelated series is
    not rebinned. kappa comes from the autocorrelation function of the slowest component;
    estimating it from the bins themselves cannot work, as it is exactly 1 at B = 1. The
    largest of many estimates overshoots the largest kappa there is, so the slowest
    component is chosen on one half of the series and its kappa estimated on the other,
    and the two ways round are averaged.
    """
    samples = np.asarray(samples)[skip:, ...]
    num_samples = samples.shape[0]
    if num_samples < 2:
        # nothing to rebin; rebinning_analysis reports the lack of bins
        return 1

    components = samples.reshape(num_samples, -1)
    if np.iscomplexobj(components):
        components = np.concatenate([components.real, components.imag], axis=1)

    first, second = (_statistical_inefficiency(half) for half in np.array_split(components, 2))
    kappa = 0.5 * float(second[np.argmax(first)] + first[np.argmax(second)])
    rebinsizes = np.arange(1, num_samples // 2 + 1)
    rebincounts = num_samples // rebinsizes
    squared_error = ((kappa**2 - 1) / (2 * kappa * rebinsizes)) ** 2 + 2 / (rebincounts - 1)
    return int(rebinsizes[np.argmin(squared_error)])


def rebinning_analysis(samples, *, rebinsize, skip=0):
    """Rebin a time series into decorrelated bins and estimate its autocorrelation time.

    The leading axis of `samples` runs over samples, every other index is a component.
    Returns the bin means, which the caller reduces to a mean and a standard error
    ``std(bins, ddof=1)/sqrt(len(bins))``, and the autocorrelation time tau, defined
    through the statistical inefficiency ``kappa = 1 + 2*tau`` so that uncorrelated
    samples give tau = 0. Components are correlated with each other, but that does not
    enter a per-component error bar; only correlation along the series does. One tau is
    reported for the whole vector, the largest over its components, since a bin size
    has to be long enough for the slowest of them. `optimal_rebinsize` chooses a
    `rebinsize` from the series.
    """
    samples = np.asarray(samples)[skip:, ...]
    num_samples = samples.shape[0]

    rebinsize = int(rebinsize)

    rebincount = num_samples // rebinsize
    if rebincount < 2:
        raise ValueError(
            f'{num_samples} samples in bins of {rebinsize} leave {rebincount} bins, '
            'too few to estimate an error'
        )
    samples = samples[: rebincount * rebinsize, ...]

    naive_std = np.std(samples, axis=0, ddof=1)
    # the bin index is the slow one: each bin has to average consecutive samples
    rebin_means = np.mean(samples.reshape(rebincount, rebinsize, *samples.shape[1:]), axis=1)
    rebin_std = np.std(rebin_means, axis=0, ddof=1)

    # kappa is the squared ratio of the error over the bins to the error the samples
    # would have if they were independent. A component that never fluctuates says
    # nothing about the correlation time, so it enters as the neutral kappa = 1.
    with np.errstate(divide='ignore', invalid='ignore'):
        kappa = rebinsize * (rebin_std / naive_std) ** 2
    kappa = np.where(naive_std > 0.0, kappa, 1.0)
    autocorrtime = max(0.5 * float(np.max(kappa) - 1.0), 0.0)

    return rebin_means, autocorrtime



def _statistical_inefficiency(samples):
    """Statistical inefficiency ``kappa = 1 + 2*sum_t rho(t)`` of a real series, rho being
    its normalized autocorrelation function; of each column of a two-dimensional one, whose
    leading axis runs over samples.

    The sum is the initial positive sequence estimator of Geyer, Stat. Sci. 7, 473 (1992):
    rho is summed in pairs ``rho(2j) + rho(2j + 1)``, which are positive for a reversible
    Markov chain, up to the first pair that is not, beyond which the noise of rho outweighs
    its signal. Unlike a window proportional to kappa it does not stop early on a series
    whose estimate happens to come out small.

    kappa is floored at 1: the noise of a short series often sums to less, which would
    understate a variance taken from it, and a Monte Carlo series is not anticorrelated.
    A series too short to correlate, or constant up to roundoff, has nothing to measure
    and gets the neutral 1.
    """
    num_samples = samples.shape[0]
    columns = samples[:, None] if samples.ndim == 1 else samples
    kappa = np.ones(columns.shape[1])
    if num_samples >= 2:
        moving = np.flatnonzero(np.ptp(columns, axis=0) > _ROUNDOFF)
        # padded to at least 2N - 1, so the circular correlation of the FFT has no lag
        # wrap around onto another; in chunks of columns, to bound the transform's memory
        num_fft = next_fast_len(2 * num_samples - 1, real=True)
        chunk = max(1, _FFT_CHUNK_ELEMENTS // num_fft)
        for start in range(0, moving.size, chunk):
            selected = moving[start : start + chunk]
            # take is a contiguous copy, several times faster than fancy indexing here
            kappa[selected] = _geyer_kappa(np.take(columns, selected, axis=1), num_fft)
    return float(kappa[0]) if samples.ndim == 1 else kappa


def _geyer_kappa(columns, num_fft):
    """`_statistical_inefficiency` of every column of `columns`, none of them constant,
    with the autocorrelation taken through FFTs of length `num_fft`.

    The transforms run along contiguous rows and in single precision, which halves their
    cost and leaves rho accurate to about 1e-7, far below its statistical noise.
    """
    num_samples, num_columns = columns.shape
    # the mean comes off in double precision: in single precision an offset large against
    # the fluctuations would swallow them
    deviations = np.empty((num_columns, num_samples), dtype=np.float32)
    np.subtract(columns.T, columns.mean(axis=0)[:, None], out=deviations, casting='same_kind')
    # divided by N rather than N - t, which keeps the estimator positive semidefinite
    power = np.abs(rfft(deviations, n=num_fft, axis=1)) ** 2
    autocovariance = irfft(power, n=num_fft, axis=1)[:, :num_samples] / num_samples
    autocorrelation = autocovariance / autocovariance[:, :1]

    pairs = autocorrelation[:, : num_samples // 2 * 2].reshape(num_columns, -1, 2).sum(axis=2)
    nonpositive = pairs <= 0.0
    num_positive = np.where(nonpositive.any(axis=1), nonpositive.argmax(axis=1), pairs.shape[1])
    positive_sum = np.sum(pairs, axis=1, where=np.arange(pairs.shape[1]) < num_positive[:, None])
    # the pairs sum rho from t = 0, which counts the leading 1 of kappa twice
    return np.maximum(2.0 * positive_sum.astype(np.float64) - 1.0, 1.0)



def standard_error(bins):
    """Return the standard error of the mean over the leading axis of `bins`.

    The bins are taken to be independent of one another, which is what the rebinning in
    `rebinning_analysis` is for. The real and imaginary parts of complex bins get errors
    of their own: a complex `np.std` would fold the two into one magnitude, which is not
    what goes on the error bar of a quantity whose parts are read separately.
    """
    if np.iscomplexobj(bins):
        std = bins.real.std(axis=0, ddof=1) + 1j * bins.imag.std(axis=0, ddof=1)
    else:
        std = bins.std(axis=0, ddof=1)
    return std / np.sqrt(bins.shape[0])

