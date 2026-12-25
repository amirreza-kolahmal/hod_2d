import warnings
from typing import Dict, Tuple, Any, Optional, Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import scipy.special as sp
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from astropy.cosmology import Planck15, FLRW
import astropy.constants as const
import astropy.units as u

__version__ = "0.6.0"


# ==============================================================================
# 1. ASTROPY CONSTANTS & LOOKUP TABLES (INCLUDING 2D BIASED-NFW JEANS TABLE)
# ==============================================================================
# G pulled from Astropy in (Mpc) * (km/s)^2 / M_sun
G_CONSTANT = const.G.to(u.Mpc * (u.km / u.s) ** 2 / u.Msun).value

# Integration grid in t = ln(y) for fast, vectorized Jeans quadrature
_JEANS_T_MIN = np.log(1e-4)
_JEANS_T_MAX = np.log(1e5)
_JEANS_N_STEPS = 3600
_JEANS_T_GRID = np.linspace(_JEANS_T_MIN, _JEANS_T_MAX, _JEANS_N_STEPS + 1)
_JEANS_DT = (_JEANS_T_MAX - _JEANS_T_MIN) / _JEANS_N_STEPS
_JEANS_Y_GRID = np.exp(_JEANS_T_GRID)
# Index 2800 corresponds to y = 10^3 (7/9 of [-4, 5] in log10); subsample by 2 -> 1401 pts
_JEANS_X_END_IDX = 2800
_JEANS_X_STRIDE = 2


def nfw_enclosed_mass(x: np.ndarray) -> np.ndarray:
    """Dimensionless NFW enclosed mass profile g(x) = ln(1+x) - x/(1+x)."""
    return np.log(1.0 + x) - (x / (1.0 + x))


_JEANS_G_Y = nfw_enclosed_mass(_JEANS_Y_GRID)


def _compute_biased_jeans_profiles(eta_vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized solver for the dimensionless isotropic Jeans velocity dispersion
    sigma_tilde(x_dm, eta_conc) of a satellite tracer with concentration
    c_gal = eta_conc * c_dm orbiting in a dark matter NFW potential (c_dm):

        sigma_tilde^2(x_dm, eta) = x_dm * (1 + eta * x_dm)^2
            * integral_{x_dm}^{inf} g(y) / [y^3 * (1 + eta * y)^2] dy

    Uses log-space trapezoidal quadrature (dy = y dt) plus the exact analytic
    asymptotic tail beyond y_max = 10^5.
    """
    eta_arr = np.atleast_1d(np.asarray(eta_vals, dtype=np.float64))
    y = _JEANS_Y_GRID[None, :]
    g_y = _JEANS_G_Y[None, :]
    eta = eta_arr[:, None]

    # Integrand in t = ln(y): g(y) / [y^2 * (1 + eta * y)^2]
    integrand = g_y / ((y ** 2) * ((1.0 + eta * y) ** 2))

    # Analytic tail: integral_{Y}^{inf} (ln y - 1) / (eta^2 * y^5) dy
    y_max = _JEANS_Y_GRID[-1]
    tail = (4.0 * np.log(y_max) - 3.0) / (16.0 * (eta_arr ** 2) * (y_max ** 4))

    trap = 0.5 * (integrand[:, :-1] + integrand[:, 1:]) * _JEANS_DT
    cum_int = np.empty_like(integrand)
    cum_int[:, -1] = tail
    cum_int[:, :-1] = np.cumsum(trap[:, ::-1], axis=1)[:, ::-1] + tail[:, None]

    sl = slice(0, _JEANS_X_END_IDX + 1, _JEANS_X_STRIDE)
    x_pos = _JEANS_Y_GRID[sl]
    dim_sigma_pos = np.sqrt(
        np.maximum(0.0, x_pos[None, :] * ((1.0 + eta * x_pos[None, :]) ** 2) * cum_int[:, sl])
    )

    x_grid = np.insert(x_pos, 0, 0.0)
    dim_sigma = np.hstack([np.zeros((len(eta_arr), 1), dtype=np.float64), dim_sigma_pos])
    return x_grid, dim_sigma


def build_jeans_interpolator() -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the standard unbiased (c_gal_bias = 1.0) dimensionless 1D velocity
    dispersion profile (x_grid, sigma_tilde(x)) for backward compatibility.
    """
    x_grid, dim_sigma_2d = _compute_biased_jeans_profiles(np.array([1.0]))
    return x_grid, dim_sigma_2d[0]


# Global Precomputed Lookup Tables (Built ONCE on import; ~10 ms)
JEANS_ETA_GRID = np.logspace(-1.0, 1.0, 81)  # Covers c_gal_bias in [0.1, 10.0]; idx 40 is 1.0
JEANS_LOG_ETA_GRID = np.log(JEANS_ETA_GRID)
JEANS_X_GRID, JEANS_DIM_SIGMA_2D = _compute_biased_jeans_profiles(JEANS_ETA_GRID)
JEANS_DIM_SIGMA = JEANS_DIM_SIGMA_2D[40]  # Exact unbiased (eta_conc = 1.0) slice

NFW_X_GRID = np.insert(np.logspace(-4.0, 3.0, 10000), 0, 0.0)
NFW_G_GRID = nfw_enclosed_mass(NFW_X_GRID)


def get_jeans_dim_sigma_profile(c_gal_bias: float) -> np.ndarray:
    """
    Returns the 1D dimensionless Jeans dispersion profile sigma_tilde(x_dm)
    at a given satellite concentration bias c_gal_bias (eta_conc > 0).
    """
    eta = float(c_gal_bias)
    if eta <= 0.0:
        raise ValueError(f"c_gal_bias must be strictly positive, got {eta}.")
    if abs(eta - 1.0) < 1e-12:
        return JEANS_DIM_SIGMA

    if JEANS_ETA_GRID[0] <= eta <= JEANS_ETA_GRID[-1]:
        log_eta = np.log(eta)
        idx = int(np.searchsorted(JEANS_LOG_ETA_GRID, log_eta))
        idx = min(max(idx, 1), len(JEANS_LOG_ETA_GRID) - 1)
        t0, t1 = JEANS_LOG_ETA_GRID[idx - 1], JEANS_LOG_ETA_GRID[idx]
        w = (log_eta - t0) / (t1 - t0)
        return (1.0 - w) * JEANS_DIM_SIGMA_2D[idx - 1] + w * JEANS_DIM_SIGMA_2D[idx]

    # Exact fallback for extreme c_gal_bias outside [0.1, 10.0]
    _, profile_2d = _compute_biased_jeans_profiles(np.array([eta]))
    return profile_2d[0]


# ==============================================================================
# 2. HELPER UTILITIES, ENVIRONMENT & MASS-CONDITIONED RANKING
# ==============================================================================
REQUIRED_COLUMNS = ["x", "y", "z", "vx", "vy", "vz", "mvir", "rvir", "rs"]

RankMethod = Literal["sliding_window", "hybrid_window", "equal_width", "equal_count"]
CentralVelMode = Literal["simbig", "vvir", "vrms"]


def calculate_rsd_factor(redshift: float, cosmo: FLRW = Planck15) -> float:
    """
    Computes velocity-to-displacement conversion factor (km/s to Mpc/h)
    for Redshift-Space Distortions (RSD).
    """
    h = cosmo.H0.value / 100.0
    H_z = cosmo.H(redshift).value
    return (H_z / h) / (1.0 + redshift)


def compute_external_halo_environment(
    coords: np.ndarray,
    masses: np.ndarray,
    rvir: np.ndarray,
    box_size: float,
    r_env: float = 5.0,
) -> np.ndarray:
    """
    Computes the total mass of neighboring host halos in the periodic spherical
    shell R_vir < d <= r_env around each halo (strictly excluding the halo itself),
    following Yuan et al. (2022) / AbacusHOD.
    """
    n_halos = len(masses)
    clean_coords = np.clip(np.mod(coords, box_size), 0.0, box_size - 1e-7)
    masses_f64 = np.asarray(masses, dtype=np.float64)
    rvir_sq = np.asarray(rvir, dtype=np.float64) ** 2

    tree = cKDTree(clean_coords, boxsize=box_size)
    pairs = tree.query_pairs(r=r_env, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(n_halos, dtype=np.float64)

    i_idx = pairs[:, 0]
    j_idx = pairs[:, 1]

    diff = np.abs(clean_coords[i_idx] - clean_coords[j_idx])
    diff = np.minimum(diff, box_size - diff)
    dist_sq = np.einsum("ij,ij->i", diff, diff)

    valid_i = dist_sq > rvir_sq[i_idx]
    valid_j = dist_sq > rvir_sq[j_idx]

    env_mass = (
        np.bincount(i_idx[valid_i], weights=masses_f64[j_idx[valid_i]], minlength=n_halos)
        + np.bincount(j_idx[valid_j], weights=masses_f64[i_idx[valid_j]], minlength=n_halos)
    )
    return env_mass


def sliding_window_ranks(
    masses: np.ndarray,
    sec_prop: np.ndarray,
    window_length: int = 201,
    chunk_size: int = 20_000,
    add_subgrid_noise: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Pure-NumPy replica of halotools.utils.sliding_conditional_percentile:
      1. Sorts by primary mass while breaking exact mass ties randomly (prevents
         halo-finder spatial/MPI file order from leaking into local windows).
      2. Assigns strict integer rank-order slots {0, ..., window_length - 1} inside
         each window (breaking exact secondary-property ties randomly).
      3. Maps integer slots into the open interval (0, 1) via (slot + u) / window_length.
    """
    n = len(masses)
    if window_length % 2 == 0 or window_length < 3:
        raise ValueError("window_length must be an odd integer >= 3.")
    if n < window_length:
        window_length = n if n % 2 == 1 else max(1, n - 1)

    if rng is None:
        rng = np.random.default_rng()

    # 1. Sort by primary mass, breaking exact mass ties randomly
    masses_f64 = np.asarray(masses, dtype=np.float64)
    order = np.lexsort((rng.random(n), masses_f64))
    y_sorted = np.asarray(sec_prop, dtype=np.float64)[order]

    # 2. Convert y_sorted to unique global ranks 0..n-1 (breaks exact y ties randomly)
    y_order = np.lexsort((rng.random(n), y_sorted))
    y_unique = np.empty(n, dtype=np.int64)
    y_unique[y_order] = np.arange(n, dtype=np.int64)

    half = window_length // 2
    int_ranks = np.empty(n, dtype=np.int64)

    # Left edge (first `half` halos use window [0 : window_length])
    w_left = y_unique[:window_length]
    int_ranks[:half] = np.sum(w_left < y_unique[:half, None], axis=1)

    # Right edge (last `half` halos use window [n - window_length : n])
    w_right = y_unique[n - window_length :]
    int_ranks[n - half :] = np.sum(w_right < y_unique[n - half :, None], axis=1)

    # Interior halos (centered window [i - half : i + half + 1], chunked for low RAM)
    n_interior = n - 2 * half
    if n_interior > 0:
        windows = sliding_window_view(y_unique, window_length)
        for start in range(0, n_interior, chunk_size):
            end = min(start + chunk_size, n_interior)
            w_chunk = windows[start:end]
            y_chunk = y_unique[half + start : half + end, None]
            int_ranks[half + start : half + end] = np.sum(w_chunk < y_chunk, axis=1)

    # 3. Map integer slots 0..W-1 into the open interval (0, 1)
    if add_subgrid_noise:
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        ranks_sorted = (int_ranks + u) / window_length
    else:
        ranks_sorted = (int_ranks + 0.5) / window_length

    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def get_mass_conditioned_ranks(
    halo_masses: np.ndarray,
    values: np.ndarray,
    n_bins: int = 100,
    method: RankMethod = "sliding_window",
    min_bin_size: int = 51,
    window_length: int = 201,
    chunk_size: int = 20_000,
    add_subgrid_noise: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Computes mass-conditioned percentile ranks normalized to (0.0, 1.0).
    """
    n_total = len(values)
    method_key = method.lower()

    if method_key in ("sliding_window", "sliding", "halotools"):
        return sliding_window_ranks(
            masses=halo_masses,
            sec_prop=values,
            window_length=window_length,
            chunk_size=chunk_size,
            add_subgrid_noise=add_subgrid_noise,
            rng=rng,
        )

    ranks = np.zeros(n_total, dtype=float)

    if method_key in ("equal_width", "fixed_width", "abacushod"):
        log_masses = np.log10(halo_masses)
        bin_edges = np.linspace(log_masses.min() - 1e-5, log_masses.max() + 1e-5, n_bins + 1)
        bin_indices = np.digitize(log_masses, bin_edges)

        for b in range(1, n_bins + 1):
            mask = bin_indices == b
            n_in_bin = np.sum(mask)
            if n_in_bin > 1:
                raw_ranks = rankdata(values[mask], method="average")
                ranks[mask] = (raw_ranks - 0.5) / n_in_bin
            elif n_in_bin == 1:
                ranks[mask] = 0.5

    elif method_key in ("hybrid_window", "hybrid"):
        log_masses = np.log10(halo_masses)
        bin_edges = np.linspace(log_masses.min() - 1e-5, log_masses.max() + 1e-5, n_bins + 1)
        bin_indices = np.digitize(log_masses, bin_edges)

        sparse_mask = np.zeros(n_total, dtype=bool)

        for b in range(1, n_bins + 1):
            mask = bin_indices == b
            n_in_bin = np.sum(mask)
            if n_in_bin >= min_bin_size:
                raw_ranks = rankdata(values[mask], method="average")
                ranks[mask] = (raw_ranks - 0.5) / n_in_bin
            elif n_in_bin > 0:
                sparse_mask |= mask

        if np.any(sparse_mask):
            w = min(min_bin_size, n_total)
            half_w = w // 2

            if rng is None:
                rng = np.random.default_rng()
            sort_idx = np.lexsort((rng.random(n_total), np.asarray(halo_masses, dtype=np.float64)))
            sorted_vals = values[sort_idx]

            inv_sort_idx = np.empty(n_total, dtype=int)
            inv_sort_idx[sort_idx] = np.arange(n_total)

            for orig_idx in np.flatnonzero(sparse_mask):
                pos = inv_sort_idx[orig_idx]
                start = max(0, min(pos - half_w, n_total - w))
                window_vals = sorted_vals[start : start + w]
                target_val = sorted_vals[pos]

                less = np.sum(window_vals < target_val)
                equal = np.sum(window_vals == target_val)
                ranks[orig_idx] = (less + 0.5 * equal) / w

    elif method_key in ("equal_count", "quantile"):
        if rng is None:
            rng = np.random.default_rng()
        mass_sort_idx = np.lexsort((rng.random(n_total), np.asarray(halo_masses, dtype=np.float64)))
        bin_chunks = np.array_split(mass_sort_idx, n_bins)

        for chunk in bin_chunks:
            n_in_bin = len(chunk)
            if n_in_bin > 1:
                raw_ranks = rankdata(values[chunk], method="average")
                ranks[chunk] = (raw_ranks - 0.5) / n_in_bin
            elif n_in_bin == 1:
                ranks[chunk] = 0.5

    else:
        raise ValueError(
            f"Unknown ranking method '{method}'. "
            "Choose 'sliding_window', 'hybrid_window', 'equal_width', or 'equal_count'."
        )

    return ranks


# ==============================================================================
# 3. SBI PRECOMPUTATION UTILITY
# ==============================================================================
def precompute_halo_ranks(
    df: Any,
    box_size: float = 400.0,
    r_env: float = 5.0,
    n_bins: int = 100,
    bin_method: RankMethod = "sliding_window",
    min_bin_size: int = 51,
    window_length: int = 201,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precomputes mass-conditioned concentration and external environment ranks
    ONCE before starting SBI inference loops. Auto-sanitizes Rockstar units if needed.
    """
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    # 1. Input Validation
    required_cols = ["mvir", "rvir", "rs", "x", "y", "z"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Input catalog is missing required columns: {missing}")

    # 2. Auto-sanitize Rockstar units onto a local copy if needed (kpc/h -> Mpc/h)
    rvir_arr = df["rvir"].to_numpy(dtype=np.float64)
    rs_arr = df["rs"].to_numpy(dtype=np.float64)
    if rvir_arr.max() > 100.0:
        rvir_arr = rvir_arr / 1000.0
        rs_arr = rs_arr / 1000.0

    conc_arr = (
        df["halo_nfw_conc"].to_numpy(dtype=np.float64)
        if "halo_nfw_conc" in df.columns
        else (rvir_arr / rs_arr)
    )

    # 3. Compute Concentration & External Shell Environment Ranks
    halo_masses = df["mvir"].to_numpy(dtype=np.float64)
    halo_coords = df[["x", "y", "z"]].to_numpy(dtype=np.float64)

    conc_ranks = get_mass_conditioned_ranks(
        halo_masses,
        conc_arr,
        n_bins=n_bins,
        method=bin_method,
        min_bin_size=min_bin_size,
        window_length=window_length,
        rng=rng,
    )

    env_mass_shell = compute_external_halo_environment(
        coords=halo_coords,
        masses=halo_masses,
        rvir=rvir_arr,
        box_size=box_size,
        r_env=r_env,
    )

    env_ranks = get_mass_conditioned_ranks(
        halo_masses,
        env_mass_shell,
        n_bins=n_bins,
        method=bin_method,
        min_bin_size=min_bin_size,
        window_length=window_length,
        rng=rng,
    )

    return conc_ranks, env_ranks


# ==============================================================================
# DEFAULT HOD PARAMETERS
# ==============================================================================
DEFAULT_HOD_PARAMS = {
    "logMmin": 12.7,
    "sigma_logM": 0.35,
    "logM1": 13.8,
    "logM0": 12.7,
    "alpha": 1.0,
    "alpha_c": 0.0,      # Default: no central velocity bias (SimBIG eta_vb.centrals)
    "alpha_s": 1.0,      # Default: unbiased Jeans kinematics (SimBIG eta_vb.satellites)
    "A_cent": 0.0,       # Default: no concentration assembly bias
    "A_sat": 0.0,
    "B_cent": 0.0,       # Default: no environment assembly bias
    "B_sat": 0.0,
    "c_gal_bias": 1.0,   # Default: satellites trace DM concentration (eta_conc = 1)
    "enable_conc_bias": False,
    "enable_env_bias": False,
}


# ==============================================================================
# 4. EXTENDED HOD MOCK ENGINE
# ==============================================================================
def generate_extended_hod_mock(
    df: Any,
    conc_ranks: np.ndarray,
    env_ranks: np.ndarray,
    hod_params: Optional[Dict[str, Any]] = None,
    rng: Optional[np.random.Generator] = None,
    apply_rsd: bool = True,
    rsd_factor: Optional[float] = None,
    redshift: float = 0.55,
    cosmo: FLRW = Planck15,
    box_size: float = 400.0,
    central_vel_mode: CentralVelMode = "simbig",
) -> pd.DataFrame:
    """
    Generates a full 3D mock galaxy catalog with 2D Assembly Bias (Concentration + Environment),
    central_prob satellite modulation, SimBIG-validated 3D Velocity Bias, Biased-NFW Jeans
    Kinematics, and optional plane-parallel RSD. Does not mutate the input halo catalog.

    Parameters
    ----------
    central_vel_mode : {'simbig', 'vvir', 'vrms'}, default='simbig'
        1D host halo velocity dispersion scale multiplied by alpha_c:
          - 'simbig' : Uses physical virial velocity V_vir directly (sigma_1d = alpha_c * V_vir),
                       matching SimBIG's Centrals_vBiasedNFWPhaseSpace convention (Hahn et al. 2023).
          - 'vvir'   : Uses isotropic 1D virial projection V_vir / sqrt(3).
          - 'vrms'   : Uses Rockstar particle dispersion halo_vrms / sqrt(3) (requires 'vrms' column).
    """
    for pid_col in ("pid", "PID"):
        if pid_col in df.columns and np.any(df[pid_col].to_numpy() != -1):
            warnings.warn(
                f"Column '{pid_col}' contains values != -1 (subhalos). "
                "HOD mocks typically expect host halos only (PID == -1)."
            )
            
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    # 1. Smart Parameter Merging & Safeguards
    params = DEFAULT_HOD_PARAMS.copy()
    if hod_params is not None:
        unrecognized = [k for k in hod_params.keys() if k not in params]
        if unrecognized:
            warnings.warn(f"Unrecognized HOD parameters ignored: {unrecognized}")
        params.update(hod_params)

    if params["alpha_c"] < 0.0:
        raise ValueError(f"alpha_c must be non-negative, got {params['alpha_c']}.")
    if params["alpha_s"] < 0.0:
        raise ValueError(f"alpha_s must be non-negative, got {params['alpha_s']}.")
    eta_conc = float(params["c_gal_bias"])
    if eta_conc <= 0.0:
        raise ValueError(f"c_gal_bias must be strictly positive, got {eta_conc}.")

    c_flag = 1.0 if params["enable_conc_bias"] else 0.0
    e_flag = 1.0 if params["enable_env_bias"] else 0.0

    # Warn if 2D assembly bias exceeds the strict number-density conservation diamond |A| + |B| <= 1
    if c_flag * abs(params["A_cent"]) + e_flag * abs(params["B_cent"]) > 1.0 + 1e-12:
        warnings.warn(
            "Central assembly bias parameters violate |A_cent| + |B_cent| <= 1; "
            "clipping in extreme quadrants may break strict number-density conservation."
        )
    if c_flag * abs(params["A_sat"]) + e_flag * abs(params["B_sat"]) > 1.0 + 1e-12:
        warnings.warn(
            "Satellite assembly bias parameters violate |A_sat| + |B_sat| <= 1; "
            "zero-clipping in extreme quadrants will inflate mean satellite counts."
        )

    if rng is None:
        rng = np.random.default_rng()

    if apply_rsd and (rsd_factor is None):
        rsd_factor = calculate_rsd_factor(redshift, cosmo)

    # 2. Extract Data (float64 for sub-kpc/h precision across Gpc/h boxes)
    halo_coords = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    halo_velocities = df[["vx", "vy", "vz"]].to_numpy(dtype=np.float64)
    halo_masses = df["mvir"].to_numpy(dtype=np.float64)
    halo_rvir = df["rvir"].to_numpy(dtype=np.float64)
    halo_rs = df["rs"].to_numpy(dtype=np.float64)

    # Auto-sanitize Rockstar units (kpc/h -> Mpc/h) to match precompute_halo_ranks
    if len(halo_rvir) > 0 and halo_rvir.max() > 100.0:
        halo_rvir = halo_rvir / 1000.0
        halo_rs = halo_rs / 1000.0

    # Precompute Heaviside median steps (+1 above 50th percentile, -1 below)
    s_conc = np.where(conc_ranks >= 0.5, 1.0, -1.0)
    s_env = np.where(env_ranks >= 0.5, 1.0, -1.0)

    # --------------------------------------------------------------------------
    # A. CENTRAL GALAXIES OCCUPATION & 3D VELOCITY BIAS
    # --------------------------------------------------------------------------
    m_cut = 10.0 ** params["logMmin"]
    p_cent_base = 0.5 * sp.erfc(np.log10(m_cut / halo_masses) / params["sigma_logM"])

    # Halotools triangular tent function min(P, 1-P) * step
    tent = np.minimum(p_cent_base, 1.0 - p_cent_base)
    raw_shift_cent = (
        c_flag * params["A_cent"] * s_conc
        + e_flag * params["B_cent"] * s_env
    )
    p_cent_eff = np.clip(p_cent_base + tent * raw_shift_cent, 0.0, 1.0)

    has_central = p_cent_eff > rng.uniform(0.0, 1.0, len(halo_masses))
    n_cent = int(np.sum(has_central))

    cent_x = halo_coords[has_central, 0] % box_size
    cent_y = halo_coords[has_central, 1] % box_size
    cent_z = halo_coords[has_central, 2] % box_size

    cent_vx = halo_velocities[has_central, 0].copy()
    cent_vy = halo_velocities[has_central, 1].copy()
    cent_vz = halo_velocities[has_central, 2].copy()

    if params["alpha_c"] > 0.0 and n_cent > 0:
        if central_vel_mode == "simbig":
            # Native SimBIG Centrals_vBiasedNFWPhaseSpace: sigma_1d = alpha_c * V_vir
            sigma_1d_cent = np.sqrt(
                (G_CONSTANT * halo_masses[has_central] * (1.0 + redshift))
                / halo_rvir[has_central]
            )
        elif central_vel_mode == "vvir":
            cent_vvir = np.sqrt(
                (G_CONSTANT * halo_masses[has_central] * (1.0 + redshift))
                / halo_rvir[has_central]
            )
            sigma_1d_cent = cent_vvir / np.sqrt(3.0)
        elif central_vel_mode == "vrms":
            if "vrms" not in df.columns:
                raise KeyError("central_vel_mode='vrms' requires a 'vrms' column in df.")
            halo_vrms = df["vrms"].to_numpy(dtype=np.float64)
            sigma_1d_cent = halo_vrms[has_central] / np.sqrt(3.0)
        else:
            raise ValueError(
                f"Unknown central_vel_mode '{central_vel_mode}'. "
                "Choose 'simbig', 'vvir', or 'vrms'."
            )

        # Apply independent 3D velocity kicks (required for radial lightcones & 3-axis RSD)
        vel_kick = rng.normal(
            0.0, params["alpha_c"] * sigma_1d_cent[:, None], size=(n_cent, 3)
        )
        cent_vx += vel_kick[:, 0]
        cent_vy += vel_kick[:, 1]
        cent_vz += vel_kick[:, 2]

    if apply_rsd:
        cent_z = (cent_z + cent_vz / rsd_factor) % box_size

    # --------------------------------------------------------------------------
    # B. SATELLITE GALAXIES OCCUPATION (central_prob MODULATION)
    # --------------------------------------------------------------------------
    m_1 = 10.0 ** params["logM1"]
    m_0 = 10.0 ** params["logM0"]

    mass_diff = np.maximum(0.0, halo_masses - m_0)
    mean_n_sat_plaw = (mass_diff / m_1) ** params["alpha"]

    sat_shift = (
        c_flag * params["A_sat"] * s_conc
        + e_flag * params["B_sat"] * s_env
    )
    sat_ab_factor = np.maximum(0.0, 1.0 + sat_shift)

    # Modulate <N_sat> by unbiased p_cent_base (Halotools / AbacusHOD convention)
    mean_n_sat_eff = mean_n_sat_plaw * p_cent_base * sat_ab_factor

    n_sat = rng.poisson(mean_n_sat_eff)
    total_sat = int(np.sum(n_sat))

    if total_sat == 0:
        return pd.DataFrame({
            "x": cent_x, "y": cent_y, "z": cent_z,
            "vx": cent_vx, "vy": cent_vy, "vz": cent_vz,
            "is_central": 1,
        })

    # --------------------------------------------------------------------------
    # C. SATELLITE POSITIONS (BIASED NFW PROFILE WITHIN R_vir)
    # --------------------------------------------------------------------------
    sat_parent_coords = np.repeat(halo_coords, n_sat, axis=0)
    sat_parent_velocities = np.repeat(halo_velocities, n_sat, axis=0)
    sat_rs_dm = np.repeat(halo_rs, n_sat, axis=0)
    sat_rvir = np.repeat(halo_rvir, n_sat, axis=0)
    sat_mvir = np.repeat(halo_masses, n_sat, axis=0)

    halo_conc_dm = (
        df["halo_nfw_conc"].to_numpy(dtype=np.float64)
        if "halo_nfw_conc" in df.columns
        else (halo_rvir / halo_rs)
    )
    sat_c_dm = np.repeat(halo_conc_dm, n_sat, axis=0)
    sat_c_gal = sat_c_dm * eta_conc

    # Sample x_gal = r / r_{s,gal} in [0, c_gal], then map to x_dm = r / r_{s,dm} in [0, c_dm]
    u_rad = rng.uniform(0.0, 1.0, total_sat)
    target_g = u_rad * nfw_enclosed_mass(sat_c_gal)
    sat_x_gal = np.interp(target_g, NFW_G_GRID, NFW_X_GRID)
    sat_x_dm = sat_x_gal / eta_conc
    sat_radii = sat_x_dm * sat_rs_dm  # Strictly bounded by R_vir for all c_gal_bias > 0

    phi = rng.uniform(0.0, 2.0 * np.pi, total_sat)
    costheta = rng.uniform(-1.0, 1.0, total_sat)
    sintheta = np.sqrt(1.0 - costheta ** 2)

    spatial_offset = np.column_stack([
        sat_radii * sintheta * np.cos(phi),
        sat_radii * sintheta * np.sin(phi),
        sat_radii * costheta,
    ])

    sat_real_coords = (sat_parent_coords + spatial_offset) % box_size
    sat_z = sat_real_coords[:, 2].copy()

    # --------------------------------------------------------------------------
    # D. SATELLITE KINEMATICS (PHYSICAL V_vir + BIASED-NFW JEANS SOLUTION)
    # --------------------------------------------------------------------------
    jeans_profile = get_jeans_dim_sigma_profile(eta_conc)
    sat_dim_sigma = np.interp(sat_x_dm, JEANS_X_GRID, jeans_profile)

    # Physical virial velocity in km/s: R_vir,phys = R_vir,com / (1 + z)
    sat_vvir = np.sqrt((G_CONSTANT * sat_mvir * (1.0 + redshift)) / sat_rvir)

    # Potential depth is set by the dark matter halo (c_dm), not the tracer (c_gal)
    g_c_dm = nfw_enclosed_mass(sat_c_dm)
    amp_factor = np.sqrt(sat_c_dm / g_c_dm)

    local_sigma = sat_vvir * amp_factor * sat_dim_sigma * params["alpha_s"]

    if params["alpha_s"] > 0.0:
        sat_vel_offsets = rng.normal(0.0, local_sigma[:, None], size=(total_sat, 3))
        sat_vx = sat_parent_velocities[:, 0] + sat_vel_offsets[:, 0]
        sat_vy = sat_parent_velocities[:, 1] + sat_vel_offsets[:, 1]
        sat_vz = sat_parent_velocities[:, 2] + sat_vel_offsets[:, 2]
    else:
        sat_vx = sat_parent_velocities[:, 0]
        sat_vy = sat_parent_velocities[:, 1]
        sat_vz = sat_parent_velocities[:, 2]

    if apply_rsd:
        sat_z = (sat_z + sat_vz / rsd_factor) % box_size

    # --------------------------------------------------------------------------
    # E. UNIFIED CATALOG
    # --------------------------------------------------------------------------
    df_cent = pd.DataFrame({
        "x": cent_x, "y": cent_y, "z": cent_z,
        "vx": cent_vx, "vy": cent_vy, "vz": cent_vz,
        "is_central": 1,
    })

    df_sat = pd.DataFrame({
        "x": sat_real_coords[:, 0], "y": sat_real_coords[:, 1], "z": sat_z,
        "vx": sat_vx, "vy": sat_vy, "vz": sat_vz,
        "is_central": 0,
    })

    return pd.concat([df_cent, df_sat], ignore_index=True)
