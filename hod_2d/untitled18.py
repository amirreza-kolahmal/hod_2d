import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.special as sp
from scipy.spatial import cKDTree
from astropy.cosmology import FlatLambdaCDM, Planck15, FLRW
from halotools.utils import sliding_conditional_percentile
from halotools.sim_manager import UserSuppliedHaloCatalog
from halotools.empirical_models import (
    AssembiasZheng07Sats,
    AssembiasZheng07Cens,
    TrivialPhaseSpace,
    NFWPhaseSpace,
    HodModelFactory,
)
from powerbox import get_power

from hod_2d.engine import (
    G_CONSTANT,
    JEANS_X_GRID,
    JEANS_DIM_SIGMA,
    NFW_X_GRID,
    NFW_G_GRID,
    DEFAULT_HOD_PARAMS,
    nfw_enclosed_mass,
    calculate_rsd_factor,
    get_mass_conditioned_ranks,
)


# ==============================================================================
# 0. EXTERNAL ENVIRONMENT METRIC + FLEXIBLE POC ENGINE
# ==============================================================================
def compute_external_halo_environment(
    coords: np.ndarray,
    masses: np.ndarray,
    rvir: np.ndarray,
    box_size: float,
    r_env: float = 5.0,
) -> np.ndarray:
    """
    Computes total mass of neighboring halos in the spherical shell R_vir < d <= r_env
    around each halo (excluding the halo itself), following Yuan et al. (2022) / AbacusHOD.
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


def generate_hod_mock(
    df,
    conc_ranks: np.ndarray,
    env_ranks: np.ndarray,
    hod_params=None,
    sat_modulation: str | None = None,
    rng=None,
    apply_rsd: bool = False,
    rsd_factor=None,
    redshift: float = 0.5,
    cosmo: FLRW = Planck15,
    box_size: float = 1000.0,
) -> pd.DataFrame:
    """Generate an HOD galaxy mock with configurable central-satellite coupling."""
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    params = DEFAULT_HOD_PARAMS.copy()
    if hod_params is not None:
        params.update(hod_params)

    mode = sat_modulation if sat_modulation is not None else params.get("sat_modulation", "central_prob")
    valid_modes = {"central_prob", "strict_veto", "none"}
    if mode not in valid_modes:
        raise ValueError(f"sat_modulation must be one of {valid_modes}, got {mode!r}")

    if rng is None:
        rng = np.random.default_rng()

    if apply_rsd and (rsd_factor is None):
        rsd_factor = calculate_rsd_factor(redshift, cosmo)

    halo_coords = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    halo_velocities = df[["vx", "vy", "vz"]].to_numpy(dtype=np.float32)
    halo_masses = df["mvir"].to_numpy(dtype=np.float32)
    halo_vrms = df["vrms"].to_numpy(dtype=np.float32)

    c_flag = 1.0 if params["enable_conc_bias"] else 0.0
    e_flag = 1.0 if params["enable_env_bias"] else 0.0

    s_conc = np.where(conc_ranks >= 0.5, 1.0, -1.0)
    s_env = np.where(env_ranks >= 0.5, 1.0, -1.0)

    # A. CENTRALS
    m_cut = 10.0 ** params["logMmin"]
    p_cent_base = 0.5 * sp.erfc(np.log10(m_cut / halo_masses) / params["sigma_logM"])

    tent = np.minimum(p_cent_base, 1.0 - p_cent_base)
    raw_shift_cent = c_flag * params["A_cent"] * s_conc + e_flag * params["B_cent"] * s_env
    p_cent_eff = np.clip(p_cent_base + tent * raw_shift_cent, 0.0, 1.0)

    has_central = p_cent_eff > rng.uniform(0.0, 1.0, len(halo_masses))

    sigma_1d = halo_vrms / np.sqrt(3.0)
    cent_x = halo_coords[has_central, 0] % box_size
    cent_y = halo_coords[has_central, 1] % box_size
    cent_z = halo_coords[has_central, 2] % box_size
    cent_vx = halo_velocities[has_central, 0]
    cent_vy = halo_velocities[has_central, 1]
    if params["alpha_c"] > 0.0:
        cent_vz = halo_velocities[has_central, 2] + rng.normal(
            0.0, params["alpha_c"] * sigma_1d[has_central]
        )
    else:
        cent_vz = halo_velocities[has_central, 2]

    if apply_rsd:
        cent_z = (cent_z + cent_vz / rsd_factor) % box_size

    # B. SATELLITES
    m_1 = 10.0 ** params["logM1"]
    m_0 = 10.0 ** params["logM0"]

    mass_diff = np.maximum(0.0, halo_masses - m_0)
    mean_n_sat_plaw = (mass_diff / m_1) ** params["alpha"]
    sat_ab_factor = np.maximum(0.0, 1.0 + c_flag * params["A_sat"] * s_conc + e_flag * params["B_sat"] * s_env)

    if mode == "central_prob":
        mean_n_sat_eff = mean_n_sat_plaw * p_cent_base * sat_ab_factor
        n_sat = rng.poisson(mean_n_sat_eff)
    elif mode == "strict_veto":
        cen_ratio = np.zeros_like(p_cent_base)
        np.divide(p_cent_base, p_cent_eff, out=cen_ratio, where=p_cent_eff > 0.0)
        mean_n_sat_eff = mean_n_sat_plaw * cen_ratio * sat_ab_factor
        n_sat = rng.poisson(mean_n_sat_eff) * has_central.astype(int)
    else:  # mode == "none"
        mean_n_sat_eff = mean_n_sat_plaw * sat_ab_factor
        n_sat = rng.poisson(mean_n_sat_eff)

    total_sat = int(np.sum(n_sat))

    if total_sat == 0:
        return pd.DataFrame({
            "x": cent_x, "y": cent_y, "z": cent_z,
            "vx": cent_vx, "vy": cent_vy, "vz": cent_vz,
            "is_central": 1,
        })

    # C. SATELLITE POSITIONS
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
    sintheta = np.sqrt(1.0 - costheta ** 2)

    spatial_offset = np.column_stack([
        sat_radii * sintheta * np.cos(phi),
        sat_radii * sintheta * np.sin(phi),
        sat_radii * costheta,
    ])
    sat_real_coords = (sat_parent_coords + spatial_offset) % box_size
    sat_z = sat_real_coords[:, 2]

    # D. SATELLITE KINEMATICS
    sat_dim_sigma = np.interp(sat_x, JEANS_X_GRID, JEANS_DIM_SIGMA)
    sat_vvir = np.sqrt((G_CONSTANT * sat_mvir) / sat_rvir)
    g_c = nfw_enclosed_mass(sat_c)
    amp_factor = np.sqrt(sat_c / g_c)
    local_sigma = sat_vvir * amp_factor * sat_dim_sigma * params["alpha_s"]

    sat_vx = sat_parent_velocities[:, 0] + rng.normal(0.0, local_sigma)
    sat_vy = sat_parent_velocities[:, 1] + rng.normal(0.0, local_sigma)
    sat_vz = sat_parent_velocities[:, 2] + rng.normal(0.0, local_sigma)

    if apply_rsd:
        sat_z = (sat_z + sat_vz / rsd_factor) % box_size

    # E. UNIFIED CATALOG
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


# ==============================================================================
# 1. CONFIGURATION & CATALOG SETUP (100 SEEDS, REAL SPACE, BIAS_MODE = "env")
# ==============================================================================
BIAS_MODE = "env"
SAT_MODULATION = "central_prob"   # Options: "central_prob" (HT/Abacus), "strict_veto", "none"
RANK_METHOD = "hybrid_window"     # Options: "hybrid_window", "equal_width", "sliding_ht"
R_ENV = 5.0
WINDOW_LENGTH = 201

N_SEEDS = 100
SEEDS = list(range(100, 100 + N_SEEDS))
POPS = ["all", "cents", "sats"]

N_GRID = 256
N_KBINS = 20

Z_MOCK = 0.5
LBOX = 1000.0
realization_id = 0

catalog_path = r"C:\Users\21-66537249\.spyder-py3\latin_hypercube_HR\out_3_pid_0.list"
params_url = "https://raw.githubusercontent.com/franciscovillaescusa/Quijote-simulations/master/latin_hypercube/latin_hypercube_params.txt"

HOD_PARAMS = {
    "logMmin": 12.7, "sigma_logM": 0.35, "logM0": 12.7, "logM1": 13.8, "alpha": 1.0,
    "enable_conc_bias": False,
    "A_cent": 0.0,
    "A_sat": 0.0,
    "enable_env_bias": True,
    "B_cent": 0.6,
    "B_sat": 0.4,
    "c_gal_bias": 1.0, "alpha_c": 0.0, "alpha_s": 1.0,
}

om_m, om_b, h_cosmo, _, _ = np.loadtxt(params_url)[realization_id]
cosmo = FlatLambdaCDM(H0=h_cosmo * 100, Om0=om_m, Ob0=om_b)
rsd_factor = calculate_rsd_factor(Z_MOCK, cosmo)

with open(catalog_path, "r") as f:
    for line in f:
        if "ID" in line and "Mvir" in line:
            cols = line.replace("#", "").split()
            break

needed_cols = ["ID", "PID", "Mvir", "Rvir", "Rs", "Vmax", "Vrms", "X", "Y", "Z", "VX", "VY", "VZ"]
df = pd.read_csv(catalog_path, sep=r"\s+", comment="#", names=cols, usecols=needed_cols, engine="c")
df = df[(df["PID"] == -1) & (df["Mvir"] > 3e11)].copy().reset_index(drop=True)
df["Rvir"] /= 1000.0
df["Rs"] /= 1000.0
df["halo_nfw_conc"] = df["Rvir"] / df["Rs"]
for c in ["X", "Y", "Z"]:
    df[c] = df[c] % LBOX

print(f"Computing external halo environment (R_vir < d <= {R_ENV} Mpc/h)...")
halo_coords_raw = df[["X", "Y", "Z"]].to_numpy()
mvir_arr = df["Mvir"].to_numpy()
rvir_arr = df["Rvir"].to_numpy()

df["halo_env"] = compute_external_halo_environment(
    halo_coords_raw, mvir_arr, rvir_arr, box_size=LBOX, r_env=R_ENV
)

df_custom = df.rename(columns={
    "Mvir": "mvir", "Rvir": "rvir", "Rs": "rs", "Vrms": "vrms",
    "X": "x", "Y": "y", "Z": "z", "VX": "vx", "VY": "vy", "VZ": "vz",
}).copy()

log_m = np.log10(mvir_arr)
env_sliding_ht = sliding_conditional_percentile(log_m, df["halo_env"].to_numpy(), window_length=WINDOW_LENGTH, seed=42)

if RANK_METHOD == "sliding_ht":
    env_ranks = env_sliding_ht
else:
    env_ranks = get_mass_conditioned_ranks(
        mvir_arr, df["halo_env"].to_numpy(), n_bins=100, method=RANK_METHOD, min_bin_size=51
    )

conc_ranks = np.zeros_like(env_ranks)
split_agree = 100.0 * np.mean((env_ranks >= 0.5) == (env_sliding_ht >= 0.5))
print(f"Median split (rank >= 0.5) agreement between POC ({RANK_METHOD}) and HT sliding window: {split_agree:.2f}%")

sec_key = "halo_env"
amp_cent = HOD_PARAMS["B_cent"]
amp_sat = HOD_PARAMS["B_sat"]

ht_cat = UserSuppliedHaloCatalog(
    Lbox=LBOX, redshift=Z_MOCK, particle_mass=8.2e10, cosmology=cosmo,
    halo_id=df["ID"].values, halo_upid=df["PID"].values, halo_hostid=df["ID"].values,
    halo_x=df["X"].values, halo_y=df["Y"].values, halo_z=df["Z"].values,
    halo_vx=df["VX"].values, halo_vy=df["VY"].values, halo_vz=df["VZ"].values,
    halo_mvir=df["Mvir"].values, halo_rvir=df["Rvir"].values, halo_rs=df["Rs"].values,
    halo_vmax=df["Vmax"].values, halo_vrms=df["Vrms"].values,
    halo_nfw_conc=df["halo_nfw_conc"].values,
    halo_env=df["halo_env"].values,
)

cens_occ = AssembiasZheng07Cens(threshold=-21, redshift=Z_MOCK, sec_haloprop_key=sec_key)
sats_occ = AssembiasZheng07Sats(
    threshold=-21, redshift=Z_MOCK, sec_haloprop_key=sec_key,
    modulate_with_cenocc=(SAT_MODULATION != "none"),
    cenocc_model=cens_occ,
)
ht_model = HodModelFactory(
    centrals_occupation=cens_occ, centrals_profile=TrivialPhaseSpace(redshift=Z_MOCK),
    satellites_occupation=sats_occ, satellites_profile=NFWPhaseSpace(redshift=Z_MOCK, conc_mass_model="direct_from_halo_catalog"),
)
for k in ["logMmin", "sigma_logM", "logM0", "logM1", "alpha"]:
    ht_model.param_dict[k] = HOD_PARAMS[k]
ht_model.param_dict["mean_occupation_centrals_assembias_param1"] = amp_cent
ht_model.param_dict["mean_occupation_satellites_assembias_param1"] = amp_sat


# ==============================================================================
# 2. PUBLICATION-GRADE P(k): CIC + INTERLACING + WINDOW DECONVOLUTION + POWERBOX
# ==============================================================================
def extract_coords(df_cat: pd.DataFrame, pop: str) -> np.ndarray:
    if pop == "all":
        return df_cat[["x", "y", "z"]].to_numpy(dtype=np.float64)
    if pop == "cents":
        return df_cat.loc[df_cat["is_central"] == 1, ["x", "y", "z"]].to_numpy(dtype=np.float64)
    return df_cat.loc[df_cat["is_central"] == 0, ["x", "y", "z"]].to_numpy(dtype=np.float64)


def _cic_paint(coords: np.ndarray, boxsize: float, ngrid: int, shift_cells: float = 0.0) -> np.ndarray:
    """Periodic Cloud-in-Cell (CIC) painting onto an ngrid^3 mesh -> overdensity delta."""
    grid = np.zeros((ngrid, ngrid, ngrid), dtype=np.float64)
    n_gal = len(coords)
    if n_gal == 0:
        return grid

    cell_size = boxsize / ngrid
    scaled = np.mod(coords / cell_size + shift_cells, ngrid)

    i0 = np.floor(scaled[:, 0]).astype(np.int64) % ngrid
    j0 = np.floor(scaled[:, 1]).astype(np.int64) % ngrid
    k0 = np.floor(scaled[:, 2]).astype(np.int64) % ngrid

    dx = scaled[:, 0] - np.floor(scaled[:, 0])
    dy = scaled[:, 1] - np.floor(scaled[:, 1])
    dz = scaled[:, 2] - np.floor(scaled[:, 2])

    tx, ty, tz = 1.0 - dx, 1.0 - dy, 1.0 - dz
    i1, j1, k1 = (i0 + 1) % ngrid, (j0 + 1) % ngrid, (k0 + 1) % ngrid

    contributions = [
        (i0, j0, k0, tx * ty * tz),
        (i1, j0, k0, dx * ty * tz),
        (i0, j1, k0, tx * dy * tz),
        (i0, j0, k1, tx * ty * dz),
        (i1, j1, k0, dx * dy * tz),
        (i1, j0, k1, dx * ty * dz),
        (i0, j1, k1, tx * dy * dz),
        (i1, j1, k1, dx * dy * dz),
    ]
    for ix, iy, iz, w in contributions:
        np.add.at(grid, (ix, iy, iz), w)

    mean_per_cell = n_gal / (ngrid ** 3)
    return grid / mean_per_cell - 1.0


_fx = np.fft.fftfreq(N_GRID, d=1.0)
_fy = np.fft.fftfreq(N_GRID, d=1.0)
_fz = np.fft.rfftfreq(N_GRID, d=1.0)

_INTERLACE_PHASE = (
    np.exp(1j * np.pi * _fx)[:, None, None]
    * np.exp(1j * np.pi * _fy)[None, :, None]
    * np.exp(1j * np.pi * _fz)[None, None, :]
)

_INV_W_CIC = 1.0 / (
    (np.sinc(_fx) ** 2)[:, None, None]
    * (np.sinc(_fy) ** 2)[None, :, None]
    * (np.sinc(_fz) ** 2)[None, None, :]
)


def interlaced_deconvolved_delta(coords: np.ndarray, boxsize: float, ngrid: int) -> np.ndarray:
    """Build interlaced, CIC-deconvolved real-space overdensity field (Sefusatti et al. 2016)."""
    delta_1 = _cic_paint(coords, boxsize, ngrid, shift_cells=0.0)
    delta_2 = _cic_paint(coords, boxsize, ngrid, shift_cells=0.5)

    dk_1 = np.fft.rfftn(delta_1)
    dk_2 = np.fft.rfftn(delta_2)

    dk_clean = 0.5 * (dk_1 + dk_2 * _INTERLACE_PHASE) * _INV_W_CIC
    return np.fft.irfftn(dk_clean, s=(ngrid, ngrid, ngrid), axes=(0, 1, 2))


k_fund = 2.0 * np.pi / LBOX
k_nyq = np.pi * N_GRID / LBOX
k_edges = np.logspace(np.log10(0.95 * k_fund), np.log10(0.75 * k_nyq), N_KBINS + 1)


def _unpack_powerspectrum(res):
    """Extract (pk_raw, k_centers) from powerbox 1.0 PowerSpectrum object."""
    if isinstance(res, tuple):
        return np.asarray(res[0], dtype=np.float64), np.asarray(res[1], dtype=np.float64)

    pk_raw = np.asarray(res.power, dtype=np.float64)
    k_arr = getattr(res, "bin_avg", None)
    if k_arr is None or np.all(~np.isfinite(k_arr)):
        k_arr = res.bin_centres

    return pk_raw, np.asarray(k_arr, dtype=np.float64)


def compute_pk_powerbox(coords: np.ndarray, boxsize: float, ngrid: int, bins_edges: np.ndarray):
    """Compute interlaced, CIC-deconvolved, shot-noise-subtracted isotropic P(k)."""
    n_gal = len(coords)
    delta = interlaced_deconvolved_delta(coords, boxsize, ngrid)

    res = get_power(
        delta,
        boxlength=boxsize,
        bins=bins_edges,
        remove_shotnoise=False,
        dimensionless=False,
        vol_normalised_power=True,
    )
    pk_raw, k_centers = _unpack_powerspectrum(res)

    shot_noise = (boxsize ** 3) / max(n_gal, 1)
    pk_clean = pk_raw - shot_noise

    valid = np.isfinite(k_centers) & np.isfinite(pk_clean) & (k_centers > 0)
    return k_centers[valid], pk_clean[valid]


# ==============================================================================
# 3. 100-SEED LOOP
# ==============================================================================
pk_custom = {pop: None for pop in POPS}
pk_ht = {pop: None for pop in POPS}
counts_custom = {pop: [] for pop in POPS}
counts_ht = {pop: [] for pop in POPS}
k_vals = None

print(f"\nRunning {N_SEEDS} seeds P(k) ({BIAS_MODE.upper()}, N_GRID={N_GRID}, rank={RANK_METHOD}, mode={SAT_MODULATION} vs HT)...")
for idx, seed in enumerate(SEEDS):
    c_mock = generate_hod_mock(
        df=df_custom, conc_ranks=conc_ranks, env_ranks=env_ranks,
        hod_params=HOD_PARAMS, sat_modulation=SAT_MODULATION,
        rng=np.random.default_rng(seed),
        apply_rsd=False, rsd_factor=rsd_factor, redshift=Z_MOCK, cosmo=cosmo, box_size=LBOX,
    )

    ht_model.populate_mock(ht_cat, seed=seed, Num_ptcl_requirement=0)
    gt = ht_model.mock.galaxy_table
    h_mock = pd.DataFrame({
        "x": gt["x"], "y": gt["y"], "z": gt["z"],
        "is_central": (gt["gal_type"] == "centrals").astype(int),
    })

    for pop in POPS:
        c_coords = extract_coords(c_mock, pop)
        h_coords = extract_coords(h_mock, pop)
        counts_custom[pop].append(len(c_coords))
        counts_ht[pop].append(len(h_coords))

        kc, pc = compute_pk_powerbox(c_coords, LBOX, N_GRID, k_edges)
        kh, ph = compute_pk_powerbox(h_coords, LBOX, N_GRID, k_edges)

        if k_vals is None:
            k_vals = kc
            for p_name in POPS:
                pk_custom[p_name] = np.zeros((N_SEEDS, len(k_vals)), dtype=np.float64)
                pk_ht[p_name] = np.zeros((N_SEEDS, len(k_vals)), dtype=np.float64)

        pk_custom[pop][idx] = pc
        pk_ht[pop][idx] = ph

    if (idx + 1) % 10 == 0 or idx == 0:
        print(f"  Completed seed {idx + 1:3d}/{N_SEEDS} (seed={seed})")


# ==============================================================================
# 4. SUMMARY COUNTS (1σ MOCK SCATTER + STANDARD ERROR OF THE MEAN)
# ==============================================================================
print(f"\n================ {N_SEEDS}-SEED COUNTS (MEAN ± 1σ_mock | SEM, {BIAS_MODE.upper()}, mode={SAT_MODULATION}) ================")
for pop in POPS:
    mc, sc = np.mean(counts_custom[pop]), np.std(counts_custom[pop], ddof=1)
    mh, sh = np.mean(counts_ht[pop]), np.std(counts_ht[pop], ddof=1)
    diff = mc - mh
    sem_diff = np.sqrt(sc**2 + sh**2) / np.sqrt(N_SEEDS)
    z_score = diff / sem_diff
    print(
        f"[{pop.upper():5s}] POC: {mc:9.1f} ± {sc:5.1f} | HT: {mh:9.1f} ± {sh:5.1f} "
        f"| Diff: {100*diff/mh:+.3f}% ({diff:+.1f} ± {sem_diff:.1f} gals, {z_score:+.2f}σ_mean)"
    )


# ==============================================================================
# 5. PLOT MEAN P(k), 1σ SINGLE-MOCK BAND & SEM OF THE MEAN DIFFERENCE
# ==============================================================================
for pop in POPS:
    p_c = pk_custom[pop]
    p_h = pk_ht[pop]

    mean_c, std_c = p_c.mean(axis=0), p_c.std(axis=0, ddof=1)
    mean_h, std_h = p_h.mean(axis=0), p_h.std(axis=0, ddof=1)

    frac_diff = (mean_c - mean_h) / mean_h
    frac_std_mock = np.sqrt(std_c**2 + std_h**2) / mean_h
    frac_sem_mean = frac_std_mock / np.sqrt(N_SEEDS)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.2], "hspace": 0.08},
        constrained_layout=True,
    )

    ax1.loglog(k_vals, mean_c, "-", color="dodgerblue", lw=1.8, label=f"POC ({SAT_MODULATION})")
    ax1.fill_between(k_vals, mean_c - std_c, mean_c + std_c, color="dodgerblue", alpha=0.18)
    ax1.loglog(k_vals, mean_h, ":", color="crimson", lw=2.2, label="Halotools")

    ax1.set_title(
        f"{N_SEEDS}-Seed Mean Power Spectrum ({BIAS_MODE.upper()}, N_grid={N_GRID}, rank={RANK_METHOD}, mode={SAT_MODULATION}) — {pop.upper()}",
        fontsize=12.0,
    )
    ax1.set_ylabel(r"Mean $\bar{P}(k)$ [$(\mathrm{Mpc}/h)^3$]", fontsize=12)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="lower left", fontsize=9.5)

    ax2.plot(k_vals, frac_diff, "-", color="dodgerblue", lw=1.6, label="Mean fractional diff")
    ax2.fill_between(
        k_vals, frac_diff - frac_std_mock, frac_diff + frac_std_mock,
        color="dodgerblue", alpha=0.15, label=r"$\pm 1\sigma$ single-mock scatter"
    )
    ax2.errorbar(
        k_vals, frac_diff, yerr=frac_sem_mean,
        fmt="o", markersize=3.5, capsize=3, color="dodgerblue", elinewidth=1.2,
        label=r"$\pm \mathrm{SEM}$ (100-seed mean)"
    )

    ax2.axhline(0.0, color="black", linestyle="--", lw=1.2)
    ax2.set_xscale("log")
    ax2.set_xlabel(r"Wavenumber $k$ [$h/\mathrm{Mpc}$]", fontsize=12)
    ax2.set_ylabel(r"$(\bar{P}_{\rm POC} - \bar{P}_{\rm HT}) / \bar{P}_{\rm HT}$", fontsize=12)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="upper left", ncol=3, fontsize=9)

    plt.show()