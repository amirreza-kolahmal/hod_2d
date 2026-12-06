from typing import Dict, Tuple, Any, Optional
import numpy as np
import pandas as pd
import scipy.special as sp
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from scipy.integrate import quad
from astropy.cosmology import Planck15, FLRW
import astropy.constants as const
import astropy.units as u
from astropy.cosmology import FlatLambdaCDM

# ==============================================================================
# 1. ASTROPY CONSTANTS & LOOKUP TABLES
# ==============================================================================
# G pulled from Astropy in (Mpc) * (km/s)^2 / M_sun
G_CONSTANT = const.G.to(u.Mpc * (u.km / u.s)**2 / u.Msun).value


def nfw_enclosed_mass(x: np.ndarray) -> np.ndarray:
    """Dimensionless NFW enclosed mass profile g(x) = ln(1+x) - x/(1+x)."""
    return np.log(1.0 + x) - (x / (1.0 + x))


def build_jeans_interpolator() -> Tuple[np.ndarray, np.ndarray]:
    """
    Precomputes dimensionless 1D velocity dispersion profile sigma_tilde(x)
    by numerically integrating the Jeans equation for isotropic NFW profiles.
    """
    x_grid = np.logspace(-4, 2.5, 1000)
    
    def jeans_integrand(v: float) -> float:
        return (np.log(1.0 + v) - (v / (1.0 + v))) / ((v**3) * (v + 1.0)**2)

    integrals = np.array([quad(jeans_integrand, x, np.inf)[0] for x in x_grid])
    dim_sigma = np.sqrt((x_grid * (1.0 + x_grid)**2) * integrals)
    
    dim_sigma = np.insert(dim_sigma, 0, 0.0)
    x_grid = np.insert(x_grid, 0, 0.0)
    
    return x_grid, dim_sigma


# Global Precomputed Lookup Tables (Built ONCE on import)
JEANS_X_GRID, JEANS_DIM_SIGMA = build_jeans_interpolator()
NFW_X_GRID = np.insert(np.logspace(-4, 2.5, 10000), 0, 0.0)
NFW_G_GRID = nfw_enclosed_mass(NFW_X_GRID)


# ==============================================================================
# 2. HELPER UTILITIES
# ==============================================================================
REQUIRED_COLUMNS = ["x", "y", "z", "vx", "vy", "vz", "mvir", "rvir", "rs", "vrms"]


def calculate_rsd_factor(redshift: float, cosmo: FLRW = Planck15) -> float:
    """
    Computes velocity-to-displacement conversion factor (km/s to Mpc/h)
    for Redshift-Space Distortions (RSD).
    """
    h = cosmo.H0.value / 100.0
    H_z = cosmo.H(redshift).value
    return (H_z / h) / (1.0 + redshift)


def get_mass_conditioned_ranks(
    halo_masses: np.ndarray, 
    values: np.ndarray, 
    n_bins: int = 100,
    method: str = "equal_count"
) -> np.ndarray:
    ranks = np.zeros_like(values, dtype=float)

    if method == "equal_count":
        mass_sort_idx = np.argsort(halo_masses)
        bin_chunks = np.array_split(mass_sort_idx, n_bins)

        for chunk in bin_chunks:
            n_in_bin = len(chunk)
            if n_in_bin > 1:
                bin_vals = values[chunk]
                raw_ranks = rankdata(bin_vals, method="average")
                ranks[chunk] = (raw_ranks - 0.5) / n_in_bin
            elif n_in_bin == 1:
                ranks[chunk] = 0.5

    elif method in ("equal_width", "fixed_width"):
        log_masses = np.log10(halo_masses)
        bin_edges = np.linspace(log_masses.min() - 1e-5, log_masses.max() + 1e-5, n_bins + 1)
        bin_indices = np.digitize(log_masses, bin_edges)

        for b in range(1, n_bins + 1):
            mask = (bin_indices == b)
            n_in_bin = np.sum(mask)
            if n_in_bin > 1:
                bin_vals = values[mask]
                raw_ranks = rankdata(bin_vals, method="average")
                ranks[mask] = (raw_ranks - 0.5) / n_in_bin
            elif n_in_bin == 1:
                ranks[mask] = 0.5
    else:
        raise ValueError("Unknown binning method. Choose equal_count or equal_width.")

    return ranks


# ==============================================================================
# 3. SBI PRECOMPUTATION UTILITY
# ==============================================================================
def precompute_halo_ranks(
    df: Any, 
    box_size: float = 400.0, 
    r_env: float = 5.0, 
    n_bins: int = 100,
    bin_method: str = "equal_count"
) -> Tuple[np.ndarray, np.ndarray]:
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    required_cols = ["mvir", "rvir", "rs", "x", "y", "z"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Input catalog is missing required columns: {missing}")
        
    if df["rvir"].max() > 100.0:
        df["rvir"] = df["rvir"] / 1000.0
        df["rs"] = df["rs"] / 1000.0

    if "halo_nfw_conc" not in df.columns:
        df["halo_nfw_conc"] = df["rvir"] / df["rs"]

    halo_masses = df["mvir"].to_numpy()
    halo_coords = np.mod(df[["x", "y", "z"]].to_numpy(), box_size)
    halo_coords = np.clip(halo_coords, 0.0, box_size - 1e-7)
    
    conc_ranks = get_mass_conditioned_ranks(
        halo_masses, df["halo_nfw_conc"].to_numpy(), n_bins=n_bins, method=bin_method
    )
    
    tree = cKDTree(halo_coords, boxsize=box_size)
    neighbor_indices = tree.query_ball_point(halo_coords, r=r_env, workers=-1)
    env_mass_density = np.array([halo_masses[idx].sum() for idx in neighbor_indices])
    
    env_ranks = get_mass_conditioned_ranks(
        halo_masses, env_mass_density, n_bins=n_bins, method=bin_method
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
    "alpha_c": 0.2,          # Central velocity bias parameter
    "alpha_s": 0.6,          # Satellite velocity bias parameter
    "A_cent": 0.0,
    "A_sat": 0.0,
    "B_cent": 0.0,
    "B_sat": 0.0,
    "c_gal_bias": 1.0,
    "enable_conc_bias": False,
    "enable_env_bias": False,
    "enable_velocity_bias": False  # <-- Explicit toggle: False = standard unbiased Jeans kinematics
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
) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    # 1. Smart Parameter Merging
    params = DEFAULT_HOD_PARAMS.copy()
    if hod_params is not None:
        unrecognized = [k for k in hod_params.keys() if k not in params]
        if unrecognized:
            import warnings
            warnings.warn(f"Unrecognized HOD parameters ignored: {unrecognized}")
        params.update(hod_params)
        
    if rng is None:
        rng = np.random.default_rng()

    if apply_rsd and (rsd_factor is None):
        rsd_factor = calculate_rsd_factor(redshift, cosmo)

    # 2. Extract Data
    halo_coords = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    halo_velocities = df[["vx", "vy", "vz"]].to_numpy(dtype=np.float32)
    halo_masses = df["mvir"].to_numpy(dtype=np.float32)
    halo_vrms = df["vrms"].to_numpy(dtype=np.float32)
        
    c_flag = 1.0 if params["enable_conc_bias"] else 0.0
    e_flag = 1.0 if params["enable_env_bias"] else 0.0
    
    # Kinematics flags: If velocity bias is disabled, alpha_c=0.0 and alpha_s=1.0 (unbiased Jeans)
    if params["enable_velocity_bias"]:
        eff_alpha_c = params["alpha_c"]
        eff_alpha_s = params["alpha_s"]
    else:
        eff_alpha_c = 0.0
        eff_alpha_s = 1.0
    
    # --------------------------------------------------------------------------
    # A. CENTRAL GALAXIES OCCUPATION & KINEMATICS
    # --------------------------------------------------------------------------
    m_cut = 10**params["logMmin"]
    p_cent_base = 0.5 * sp.erfc(np.log10(m_cut / halo_masses) / params["sigma_logM"])
    
    raw_shift_cent = (c_flag * params["A_cent"] * (conc_ranks - 0.5) +
                      e_flag * params["B_cent"] * (env_ranks - 0.5))
    cent_shift = 4.0 * (p_cent_base * (1.0 - p_cent_base)) * raw_shift_cent
    p_cent_eff = np.clip(p_cent_base + cent_shift, 0.0, 1.0)
    
    rand_fs = rng.uniform(0.0, 1.0, len(halo_masses))
    has_central = p_cent_eff > rand_fs
    df["has_central"] = has_central.astype(int)
    
    cent_x = halo_coords[has_central, 0] % box_size
    cent_y = halo_coords[has_central, 1] % box_size
    cent_z = halo_coords[has_central, 2] % box_size
    
    cent_vx = halo_velocities[has_central, 0]
    cent_vy = halo_velocities[has_central, 1]
    
    # Centrals: alpha_c = 0.0 means centrals stay locked to halo bulk vz
    if eff_alpha_c > 0.0:
        sigma_1d = halo_vrms / np.sqrt(3.0)
        cent_vz = halo_velocities[has_central, 2] + rng.normal(0.0, eff_alpha_c * sigma_1d[has_central])
    else:
        cent_vz = halo_velocities[has_central, 2]
    
    if apply_rsd:
        cent_z = (cent_z + cent_vz / rsd_factor) % box_size

    # --------------------------------------------------------------------------
    # B. SATELLITE GALAXIES OCCUPATION
    # --------------------------------------------------------------------------
    m_1 = 10**params["logM1"]
    m_0 = 10**params["logM0"]

    mass_diff = np.maximum(0.0, halo_masses - m_0)
    mean_n_sat_base = (mass_diff / m_1) ** params["alpha"]
    
    sat_shift = (c_flag * params["A_sat"] * (conc_ranks - 0.5) +
                 e_flag * params["B_sat"] * (env_ranks - 0.5))
    mean_n_sat_eff = mean_n_sat_base * np.maximum(0.0, 1.0 + sat_shift)
    
    n_sat = rng.poisson(mean_n_sat_eff) * has_central.astype(int)
    df["n_sat"] = n_sat
    total_sat = np.sum(n_sat)
    
    if total_sat == 0:
        return pd.DataFrame({
            "x": cent_x, "y": cent_y, "z": cent_z,
            "vx": cent_vx, "vy": cent_vy, "vz": cent_vz,
            "is_central": 1
        })

    # --------------------------------------------------------------------------
    # C. SATELLITE POSITIONS
    # --------------------------------------------------------------------------
    sat_parent_coords = np.repeat(halo_coords, n_sat, axis=0)
    sat_parent_velocities = np.repeat(halo_velocities, n_sat, axis=0)
    sat_rs = np.repeat(df["rs"].to_numpy(), n_sat, axis=0)
    sat_rvir = np.repeat(df["rvir"].to_numpy(), n_sat, axis=0)
    sat_mvir = np.repeat(df["mvir"].to_numpy(), n_sat, axis=0)
    
    sat_c = np.repeat(df["halo_nfw_conc"].to_numpy(), n_sat, axis=0) * params["c_gal_bias"]
    
    u = rng.uniform(0.0, 1.0, total_sat)
    target_g = u * nfw_enclosed_mass(sat_c)
    sat_x = np.interp(target_g, NFW_G_GRID, NFW_X_GRID)
    sat_radii = sat_x * sat_rs
    
    phi = rng.uniform(0.0, 2.0 * np.pi, total_sat)
    costheta = rng.uniform(-1.0, 1.0, total_sat)
    sintheta = np.sqrt(1.0 - costheta**2)
    
    spatial_offset = np.column_stack([
        sat_radii * sintheta * np.cos(phi),
        sat_radii * sintheta * np.sin(phi),
        sat_radii * costheta
    ])
    
    sat_real_coords = (sat_parent_coords + spatial_offset) % box_size
    sat_z = sat_real_coords[:, 2]

    # --------------------------------------------------------------------------
    # D. SATELLITE KINEMATICS
    # --------------------------------------------------------------------------
    # Satellites: eff_alpha_s = 1.0 means pure dark matter Jeans dispersion
    sat_dim_sigma = np.interp(sat_x, JEANS_X_GRID, JEANS_DIM_SIGMA)
    sat_vvir = np.sqrt((G_CONSTANT * sat_mvir) / sat_rvir)
    g_c = nfw_enclosed_mass(sat_c)
    amp_factor = np.sqrt(sat_c / g_c)
    
    local_sigma = sat_vvir * amp_factor * sat_dim_sigma * eff_alpha_s
    
    sat_vx = sat_parent_velocities[:, 0] + rng.normal(0.0, local_sigma)
    sat_vy = sat_parent_velocities[:, 1] + rng.normal(0.0, local_sigma)
    sat_vz = sat_parent_velocities[:, 2] + rng.normal(0.0, local_sigma)
    
    if apply_rsd:
        sat_z = (sat_z + sat_vz / rsd_factor) % box_size
    
    # --------------------------------------------------------------------------
    # E. UNIFIED CATALOG
    # --------------------------------------------------------------------------
    df_cent = pd.DataFrame({
        "x": cent_x, "y": cent_y, "z": cent_z,
        "vx": cent_vx, "vy": cent_vy, "vz": cent_vz,
        "is_central": 1
    })
    
    df_sat = pd.DataFrame({
        "x": sat_real_coords[:, 0], "y": sat_real_coords[:, 1], "z": sat_z,
        "vx": sat_vx, "vy": sat_vy, "vz": sat_vz,
        "is_central": 0
    })
    
    return pd.concat([df_cent, df_sat], ignore_index=True)



# ==============================================================================
# 5. EXECUTION DRIVER: LOAD DATA, PRECOMPUTE & GENERATE MOCK
# ==============================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # --------------------------------------------------------------------------
    # A. CONFIGURATION & COSMOLOGY
    # --------------------------------------------------------------------------
    catalog_path = r"C:\Users\21-66537249\.spyder-py3\latin_hypercube_HR\out_3_pid_0.list"
    output_path = r"C:\Users\21-66537249\.spyder-py3\hod_2d_no_velbias.npy"
    params_url = "https://raw.githubusercontent.com/franciscovillaescusa/Quijote-simulations/master/latin_hypercube/latin_hypercube_params.txt"
    realization_id = 0

    Z_MOCK = 0.5
    LBOX = 1000.0

    print(f"Loading exact cosmology for Realization {realization_id}...")
    lh_params = np.loadtxt(params_url)
    om_m, om_b, h_cosmo, n_s, sig8 = lh_params[realization_id]
    print(f"Cosmology -> Omega_m: {om_m:.4f} | h: {h_cosmo:.4f} | sigma_8: {sig8:.4f}")

    quijote_cosmo = FlatLambdaCDM(H0=h_cosmo * 100, Om0=om_m, Ob0=om_b)
    rsd_factor = calculate_rsd_factor(Z_MOCK, quijote_cosmo)

    # --------------------------------------------------------------------------
    # B. LOAD & SANITIZE HALO CATALOG
    # --------------------------------------------------------------------------
    print("\nLoading Quijote halo catalog...")
    with open(catalog_path, "r") as f:
        for line in f:
            if "ID" in line and "Mvir" in line:
                cols = line.replace("#", "").split()
                break

    needed_cols = [
        "ID", "PID", "Mvir", "Rvir", "Rs", "Vrms",
        "X", "Y", "Z", "VX", "VY", "VZ"
    ]

    df_halos = pd.read_csv(
        catalog_path,
        sep=r"\s+",
        comment="#",
        names=cols,
        usecols=needed_cols,
        engine="c",
    )

    # Filter distinct main halos above mass threshold
    df_halos = df_halos[(df_halos["PID"] == -1) & (df_halos["Mvir"] > 3e11)].copy()

    # Normalize column names to lowercase to match engine requirements
    df_halos.rename(columns={
        "Mvir": "mvir", "Rvir": "rvir", "Rs": "rs", "Vrms": "vrms",
        "X": "x", "Y": "y", "Z": "z",
        "VX": "vx", "VY": "vy", "VZ": "vz"
    }, inplace=True)

    # Convert Rockstar kpc/h -> Mpc/h
    df_halos["rvir"] = df_halos["rvir"] / 1000.0
    df_halos["rs"] = df_halos["rs"] / 1000.0
    df_halos["halo_nfw_conc"] = df_halos["rvir"] / df_halos["rs"]

    # Periodic coordinate boundary safety
    df_halos["x"] = df_halos["x"] % LBOX
    df_halos["y"] = df_halos["y"] % LBOX
    df_halos["z"] = df_halos["z"] % LBOX

    print(f"Loaded {len(df_halos):,} distinct host halos.")

    # --------------------------------------------------------------------------
    # C. PRECOMPUTE MASS-CONDITIONED RANKS
    # --------------------------------------------------------------------------
    print("Precomputing mass-conditioned concentration & environment ranks...")
    conc_ranks, env_ranks = precompute_halo_ranks(
        df=df_halos,
        box_size=LBOX,
        r_env=5.0,
        n_bins=100,
        bin_method="equal_count"
    )

    # --------------------------------------------------------------------------
    # D. PARAMETERS: MATCHED TO HALOTOOLS (VELOCITY BIAS OFF)
    # --------------------------------------------------------------------------
    matched_hod_params = {
        # Baseline Zheng et al. (2007)
        "logMmin": 12.7,
        "sigma_logM": 0.35,
        "logM0": 12.7,
        "logM1": 13.8,
        "alpha": 1.0,

        # Concentration Assembly Bias (Matching A_cent=0.6, A_sat=0.4)
        "enable_conc_bias": True,
        "A_cent": 0.6,
        "A_sat": 0.4,

        # Environment Bias (Turned Off to Match Halotools Baseline)
        "enable_env_bias": False,
        "B_cent": 0.0,
        "B_sat": 0.0,

        # Satellite Radial Profile Profile (DM Halo-tracing)
        "c_gal_bias": 1.0,

        # Kinematics: Velocity Bias Turned Off (Pure Dark Matter Jeans Dynamics)
        "enable_velocity_bias": False,
        "alpha_c": 0.0,
        "alpha_s": 1.0
    }

    # --------------------------------------------------------------------------
    # E. POPULATE MOCK
    # --------------------------------------------------------------------------
    print("\nPopulating Custom Mock Engine...")
    rng = np.random.default_rng(42)

    custom_mock_df = generate_extended_hod_mock(
        df=df_halos,
        conc_ranks=conc_ranks,
        env_ranks=env_ranks,
        hod_params=matched_hod_params,
        rng=rng,
        apply_rsd=False,                 # Set False if comparing in real space
        rsd_factor=rsd_factor,
        redshift=Z_MOCK,
        cosmo=quijote_cosmo,
        box_size=LBOX
    )

    # --------------------------------------------------------------------------
    # F. SAVE .NPY RECORD ARRAY
    # --------------------------------------------------------------------------
    np.save(output_path, custom_mock_df.to_records(index=False))
    print(f"Successfully saved {len(custom_mock_df):,} galaxies to:\n  {output_path}\n")

    n_total = len(custom_mock_df)
    n_cens = np.sum(custom_mock_df["is_central"] == 1)
    n_sats = np.sum(custom_mock_df["is_central"] == 0)

    print("-" * 50)
    print(f"Total Galaxies in Mock: {n_total:,}")
    print(f"Central Galaxies:       {n_cens:,} ({n_cens/n_total*100:.1f}%)")
    print(f"Satellite Galaxies:     {n_sats:,} ({n_sats/n_total*100:.1f}%)")
    print("-" * 50)

    # --------------------------------------------------------------------------
    # G. SLICE VISUALIZATION (MATCHING HALOTOOLS SLICE)
    # --------------------------------------------------------------------------
    z_coords = custom_mock_df["z"].values
    slab_mask = (z_coords >= 500.0) & (z_coords <= 520.0)

    cent_mask = (custom_mock_df["is_central"] == 1) & slab_mask
    sat_mask = (custom_mock_df["is_central"] == 0) & slab_mask

    plt.figure(figsize=(10, 10))
    plt.gca().set_aspect("equal")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.scatter(
        custom_mock_df.loc[cent_mask, "x"],
        custom_mock_df.loc[cent_mask, "y"],
        c="dodgerblue",
        s=3,
        alpha=0.6,
        label="Centrals"
    )
    plt.scatter(
        custom_mock_df.loc[sat_mask, "x"],
        custom_mock_df.loc[sat_mask, "y"],
        c="crimson",
        s=6,
        alpha=0.8,
        label="Satellites"
    )
    plt.xlim(0, LBOX)
    plt.ylim(0, LBOX)
    plt.xlabel("X [Mpc/h]", fontsize=12)
    plt.ylabel("Y [Mpc/h]", fontsize=12)
    plt.title(
        f"Custom Engine: Quijote Realization {realization_id} (Concentration Bias Only)\nSlice: 500-520 Mpc/h",
        fontsize=14
    )
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()

    print(f"Total Galaxies in Slice:     {np.sum(slab_mask):,}")
    print(f"Central Galaxies in Slice:   {np.sum(cent_mask):,}")
    print(f"Satellite Galaxies in Slice: {np.sum(sat_mask):,}")