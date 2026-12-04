import numpy as np
from scipy.ndimage import uniform_filter


def boxcar(
    arr: np.ndarray, looks: tuple[int, int], stride: tuple[int, int] | int | None = None
) -> np.ndarray:
    if np.count_nonzero(np.isnan(arr)) > 0:
        raise ValueError('boxcar input contains NaN')
    az_looks, rg_looks = looks
    if stride is None:
        stride = looks
    elif isinstance(stride, int):
        stride = (stride, stride)
    az_stride, rg_stride = stride
    if not np.issubdtype(arr.dtype, np.inexact):
        arr = arr.astype(np.float64)
    size = (1,) * (arr.ndim - 2) + (az_looks, rg_looks)
    mean = uniform_filter(arr, size=size, mode='constant')
    # keep complete windows only, indexed like sliding_window_view; scipy centres at size // 2
    az_half, rg_half = az_looks // 2, rg_looks // 2
    az_end = arr.shape[-2] - (az_looks - 1 - az_half)
    rg_end = arr.shape[-1] - (rg_looks - 1 - rg_half)
    return mean[..., az_half:az_end:az_stride, rg_half:rg_end:rg_stride]


def coherence(
    slc1: np.ndarray, slc2: np.ndarray, looks: tuple[int, int],
    stride: tuple[int, int] | int | None = None,
) -> np.ndarray:
    _, coherence = covariance_pair(slc1, slc2, looks, stride)
    return coherence


def covariance_pair(
    slc1: np.ndarray, slc2: np.ndarray, looks: tuple[int, int],
    stride: tuple[int, int] | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    covariance = boxcar(slc1 * np.conj(slc2), looks, stride) # complex
    power_a = boxcar(np.abs(slc1) ** 2, looks, stride)
    power_b = boxcar(np.abs(slc2) ** 2, looks, stride)
    coherence = np.abs(covariance) / np.sqrt(power_a * power_b) # magnitude
    return covariance, coherence


def covariance_matrix(
    slc_sub: np.ndarray, looks: tuple[int, int], stride: tuple[int, int] | int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Full pairwise complex covariance and coherence-magnitude matrices across a look stack.
    slc_sub is a complex look stack of shape (n_sub, n_az, n_rg)

    Returns
    -------
    covariance : numpy.ndarray, complex, shape (n_sub, n_sub, n_az_ml, n_rg_ml)
    coherence : numpy.ndarray, real, shape (n_sub, n_sub, n_az_ml, n_rg_ml)
    """
    n_sub = slc_sub.shape[0]
    outer = slc_sub[:, None, :, :] * np.conj(slc_sub[None, :, :, :])
    covariance = boxcar(outer, looks, stride)
    diag_idx = np.arange(n_sub)
    power = np.real(covariance[diag_idx, diag_idx])
    covariance[diag_idx, diag_idx] = power
    coherence = np.abs(covariance) / np.sqrt(power[:, None] * power[None, :])
    return covariance, coherence


def mean_coherence(coherence_matrix: np.ndarray) -> np.ndarray:
    """Mean coherence across all N-choose-2 sub-aperture pairs, per pixel."""
    n_sub = coherence_matrix.shape[0]
    iu = np.triu_indices(n_sub, k=1)
    return coherence_matrix[iu].mean(axis=0)


def multilook_intensity(
    slc_sub: np.ndarray, looks: tuple[int, int], stride: tuple[int, int] | int | None = None
) -> np.ndarray:
    return boxcar(np.abs(slc_sub) ** 2, looks, stride)


def entropy(covariance: np.ndarray) -> np.ndarray:
    """Shannon entropy of the normalized covariance eigenvalue spectrum, per pixel, in [0, 1] (log_N base)."""
    n_sub = covariance.shape[0]
    mat = np.moveaxis(covariance, (0, 1), (-2, -1))   # (n_az_ml, n_rg_ml, n_sub, n_sub)
    eigvals = np.linalg.eigvalsh(mat)
    eigvals = np.clip(eigvals, 0.0, None)
    p = eigvals / eigvals.sum(axis=-1, keepdims=True)
    h = -np.sum(p * np.log(np.where(p > 0, p, 1.0)), axis=-1)  # (n_az_ml, n_rg_ml)
    return h / np.log(n_sub)

def _diffphase_from_nn_covariance(cv_nn, sub_axis=-1):
    """Inter-aperture phase mean/variance from nearest-neighbour covariances along sub_axis."""
    # check sarpy implementation [nonuniform aperture spacing, not working on nearest neighb.]
    phasor = cv_nn / np.abs(cv_nn)
    mean_phasor = np.mean(phasor, axis=sub_axis)
    M = np.angle(mean_phasor)
    V = 1 - np.abs(mean_phasor)
    return M, V


def diffphase_statistics(covariance_sub):
    """Inter-aperture phase mean/variance from a multilooked sub-aperture covariance matrix."""
    cv_nn = np.diagonal(covariance_sub, offset=1, axis1=0, axis2=1) # nearest subaperture neighb. covariance
    return _diffphase_from_nn_covariance(cv_nn, sub_axis=-1)


def diffphase_statistics_slc(slc_sub):
    #full resolution; directly from slc_sub
    cv_nn = slc_sub[:-1] * slc_sub[1:].conj() # nearest neighb. covariance, shape (n_sub-1, n_az, n_rg)
    return _diffphase_from_nn_covariance(cv_nn, sub_axis=0)
    

def point_target_score(slc_sub: np.ndarray, dphimean: np.ndarray) -> np.ndarray:
    """Squared magnitude (R^2) of the correlation coefficient between the single-look
    sub-aperture stack and the best-fitting point-target phasor exp(j*n*dphimean),
    per pixel."""
    n_sub = slc_sub.shape[0]
    n = np.arange(n_sub).reshape((n_sub,) + (1,) * dphimean.ndim)
    # dphimean follows diffphase_statistics_slc's convention: phase of x_n * conj(x_{n+1}),
    # i.e. the negative of the true per-step increment, hence the minus sign here.
    model = np.exp(-1j * n * dphimean[None, ...])
    numerator = np.abs(np.sum(slc_sub * np.conj(model), axis=0)) ** 2
    denominator = n_sub * np.sum(np.abs(slc_sub) ** 2, axis=0)
    return numerator / denominator


def point_target_score_ml(covariance: np.ndarray, n_theta: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Multilooked point-target score: fit of a linear phase ramp across the sub-apertures to the
    coherence matrix, using all N(N-1)/2 pairs, per pixel.

    covariance : complex, shape (n_sub, n_sub, ...), e.g. from covariance_matrix.
    Score R = max over theta of a^H G a / N^2, with G the complex coherence matrix and
    a_n = exp(j n theta) the stationary point-target model (phase step theta = sub-pixel azimuth
    position). R is 1 for a single coherent scatterer and drops towards 1/N for speckle; pairs are
    weighted by their coherence, so the speckle floor falls with the number of looks.
    theta is searched on n_theta steps over [-pi, pi). Returns (R, best theta [rad]).
    theta is the true per-step phase increment, the negative of diffphase_statistics' mean.
    Pixels with a non-finite or zero-power covariance come back NaN in both outputs.
    """
    n_sub = covariance.shape[0]
    power = np.real(np.einsum('ii...->i...', covariance))
    gamma = covariance / np.sqrt(power[:, None] * power[None, :])
    # a^H G a = N + 2 Re sum_m exp(+j m theta) D_m, with D_m the sum of the m-th upper diagonal of G
    diag_sums = [np.sum([gamma[i, i + m] for i in range(n_sub - m)], axis=0) for m in range(1, n_sub)]
    best = np.full(covariance.shape[2:], -np.inf)
    best_theta = np.zeros(covariance.shape[2:])
    for theta in np.linspace(-np.pi, np.pi, n_theta, endpoint=False):
        q = n_sub + 2 * np.real(sum(np.exp(1j * m * theta) * d for m, d in enumerate(diag_sums, start=1)))
        better = q > best
        best = np.where(better, q, best)
        best_theta = np.where(better, theta, best_theta)
    # q is NaN at no-data pixels and never beats -inf there; report those as NaN
    found = np.isfinite(best)
    return np.where(found, best / n_sub ** 2, np.nan), np.where(found, best_theta, np.nan)


def normalized_variance(slc_sub: np.ndarray) -> np.ndarray:
    #Variance of single-look log-intensity across sub-apertures
    log_intensity = np.log(np.abs(slc_sub) ** 2)
    # log_intensity is Gumbel with Var = pi^2/6 for Gaussian speckle
    return log_intensity.var(axis=0, ddof=1)


def normalized_variance_ml(covariance: np.ndarray) -> np.ndarray:
    """Variance of multilooked log-power across sub-apertures, from a covariance matrix diagonal."""
    diag_idx = np.arange(covariance.shape[0])
    power = np.real(covariance[diag_idx, diag_idx])  # (n_sub, n_az_ml, n_rg_ml)
    return np.log(power).var(axis=0, ddof=1)


def _orthogonal_quadratic_design(n_sub: int) -> tuple[np.ndarray, np.ndarray]:
    """Centered linear and quadratic regressors over the discrete sub-aperture index,
    mutually orthogonal (and orthogonal to a constant) by symmetry."""
    if n_sub < 3:
        raise ValueError(f"n_sub must be >= 3 for a quadratic fit, got {n_sub}")
    n = np.arange(n_sub, dtype=float)
    n -= n.mean()
    return n, n ** 2 - np.mean(n ** 2)


def _log_intensity_polynomial(log_intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lin, quad = _orthogonal_quadratic_design(log_intensity.shape[0])
    linear = np.tensordot(lin, log_intensity, axes=(0, 0)) / np.sum(lin ** 2)
    quadratic = np.tensordot(quad, log_intensity, axes=(0, 0)) / np.sum(quad ** 2)
    return linear, quadratic


def qdeviation(linear: np.ndarray, quadratic: np.ndarray, n_sub: int) -> np.ndarray:
    """Maximum absolute difference, over sub-aperture index, between the fitted
    linear+quadratic model and the intercept-only (mean) model, per pixel."""
    lin, quad = _orthogonal_quadratic_design(n_sub)
    shape = (n_sub,) + (1,) * linear.ndim
    deviation = np.abs(linear[None, ...] * lin.reshape(shape) + quadratic[None, ...] * quad.reshape(shape))
    return deviation.max(axis=0)


def intensity_polynomial(slc_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear and quadratic coefficients of single-look log-intensity across sub-apertures,
    from orthogonal polynomial regression."""
    log_intensity = np.log(np.abs(slc_sub) ** 2)
    return _log_intensity_polynomial(log_intensity)


def intensity_polynomial_ml(covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """As intensity_polynomial, but from a multilooked covariance matrix diagonal."""
    diag_idx = np.arange(covariance.shape[0])
    power = np.real(covariance[diag_idx, diag_idx])  # (n_sub, n_az_ml, n_rg_ml)
    return _log_intensity_polynomial(np.log(power))


def intensity_to_rgb(
    intensity: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0, gamma: float = 1.0
) -> np.ndarray:
    #Percentile-stretch a 3-channel intensity of shape (3, H, W) into an 8-bit RGB image.
    channels = []
    for c in range(intensity.shape[0]):
        chan = intensity[c]
        lo, hi = np.percentile(chan, [low_pct, high_pct])
        chan = np.clip((chan - lo) / (hi - lo), 0.0, 1.0)
        if gamma != 1.0:
            chan = chan ** (1.0 / gamma)
        channels.append(chan)
    rgb = np.stack(channels, axis=-1)
    return (rgb * 255).astype(np.uint8)
