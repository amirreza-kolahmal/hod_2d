# hod_2d

A vectorized Python Extended HOD mock galaxy catalog generator featuring **2D Assembly Bias** (halo concentration + local environment) and **Jeans satellite kinematics**, built for fast forward-modeling and Simulation-Based Inference (SBI).

## Installation

```bash
pip install git+[https://github.com/amirrezakolahmal/hod_2d.git](https://github.com/amirrezakolahmal/hod_2d.git)

QuickStart

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from hod_2d.engine import (
    DEFAULT_HOD_PARAMS,
    precompute_halo_ranks,
    generate_extended_hod_mock,
)

# 1. Load preprocessed host halo catalog (structured .npy, Parquet, or CSV)
df_halos = pd.read_parquet("rockstar_host_halos.parquet")

box_size = 1000.0  # Mpc/h
cosmo = FlatLambdaCDM(H0=67.11, Om0=0.3175, Ob0=0.049)

# 2. Precompute 2D assembly bias ranks ONCE outside your SBI sampling loop
conc_ranks, env_ranks = precompute_halo_ranks(df_halos, box_size=box_size)

# 3. Configure HOD + assembly bias parameters
hod_params = {
    **DEFAULT_HOD_PARAMS,
    "logMmin": 13.65,
    "sigma_logM": 0.20,
    "logM0": 14.00,
    "logM1": 14.00,
    "alpha": 1.10,
    "enable_conc_bias": True,
    "enable_env_bias": False,
}

# 4. Generate mock galaxy catalog
rng = np.random.default_rng(42)
galaxy_mock = generate_extended_hod_mock(
    df=df_halos,
    conc_ranks=conc_ranks,
    env_ranks=env_ranks,
    hod_params=hod_params,
    rng=rng,
    apply_rsd=True,
    redshift=0.5,
    cosmo=cosmo,
    box_size=box_size,
)
