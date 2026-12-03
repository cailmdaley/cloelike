"""Traced JAX speed path vs cloe-org CAMB path in EuclidLikelihood_5x2pt."""

from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from cloelib.cosmology.camb_cosmology import (  # noqa: E402
    CAMBBackground,
    CAMBNonLinearPerturbations,
)
from cloelib.cosmology.cosmopower_jax_traced import (  # noqa: E402
    TracedBackground,
    TracedLinearPerturbations,
    TracedNonLinearPerturbations,
)
from cloelike.EuclidLikelihood_CMBLensingCross import EuclidLikelihood_5x2pt  # noqa: E402

jax.config.update("jax_enable_x64", True)

NB_BINS = 2
Z_ARR = np.linspace(0.01, 2.5, 250)
LMAX = 1000
N_BANDS = 8
ELLS_FULL = np.arange(LMAX + 1, dtype=float)
BAND_EDGES = np.geomspace(50.0, LMAX, N_BANDS + 1)
ELLS_EFF = 0.5 * (BAND_EDGES[:-1] + BAND_EDGES[1:])


def _gaussian_nz(mean, width=0.15):
    nz = np.exp(-0.5 * ((Z_ARR - mean) / width) ** 2)
    return nz / np.trapezoid(nz, Z_ARR)


DNDZ = np.array([_gaussian_nz(m) for m in (0.5, 1.2)])
BINS = range(1, NB_BINS + 1)
ALL_KEYS = (
    [("CMBL", "SHE", 1, i) for i in BINS]
    + [("CMBL", "POS", 1, i) for i in BINS]
    + [("SHE", "SHE", i, j) for i in BINS for j in BINS if j >= i]
    + [("POS", "SHE", i, j) for i in BINS for j in BINS]
    + [("POS", "POS", i, j) for i in BINS for j in BINS if j >= i]
)


def _mixing_matrices():
    """Simple top-hat bandpower windows (n_bands, lmax + 1), wrapped with .array as euclidlib."""
    win = np.zeros((N_BANDS, LMAX + 1))
    for b in range(N_BANDS):
        mask = (ELLS_FULL >= BAND_EDGES[b]) & (ELLS_FULL < BAND_EDGES[b + 1])
        win[b, mask] = 1.0 / np.sum(mask)
    mix = {}
    for key in ALL_KEYS:
        if key[:2] == ("SHE", "SHE"):
            arr = np.zeros((2, N_BANDS, LMAX + 1))
            arr[0] = win
            mix[key] = SimpleNamespace(array=arr)
        else:
            mix[key] = SimpleNamespace(array=win)
    return mix


def _zero_cells():
    cells = {}
    for key in ALL_KEYS:
        n_she = sum(1 for p in key[:2] if p == "SHE")
        if n_she == 0:
            cells[key] = np.zeros(N_BANDS)
        elif n_she == 1:
            cells[key] = np.zeros((2, N_BANDS))
        else:
            cells[key] = np.zeros((2, 2, N_BANDS))
    return cells


def _pack_cells(vec):
    cells = {}
    offset = 0
    for key in ALL_KEYS:
        block = vec[offset : offset + N_BANDS]
        offset += N_BANDS
        n_she = sum(1 for p in key[:2] if p == "SHE")
        if n_she == 0:
            cells[key] = block
        elif n_she == 1:
            arr = np.zeros((2, N_BANDS))
            arr[0] = block
            cells[key] = arr
        else:
            arr = np.zeros((2, 2, N_BANDS))
            arr[0, 0] = block
            cells[key] = arr
    return cells


def _params(**overrides):
    p = {
        "H0": 67.66,
        "Omega_cdm0": 0.26066675992680977,
        "Omega_b0": 0.04897468161869667,
        "w0": -1.0,
        "wa": 0.0,
        "Omega_k0": 0.0,
        "ns": 0.9665,
        "As": 2.1049988209300684e-9,
        "alpha_s": 0.0,
        "mnu": 0.06,
        "gamma_MG": 0.545,
        "N_mnu": 1,
        "AIA": 0.5,
        "CIA": 0.0134,
        "EtaIA": 1.0,
        "z0IA": 0.62,
        "log10TAGN": 7.8,
        "b1_photo_bin0": 1.1,
        "b1_photo_bin1": 1.5,
        **{f"magnification_bias_{i}": 0.4 for i in BINS},
        **{f"dz_pos_{i}": 0.01 * i for i in BINS},
        **{f"width_pos_{i}": 1.0 for i in BINS},
        **{f"dz_shear_{i}": -0.01 * i for i in BINS},
        **{f"width_shear_{i}": 1.0 for i in BINS},
        **{f"multiplicative_bias_{i}": 0.01 for i in BINS},
    }
    p.update(overrides)
    return p


def test_coupled_5x2pt_traced_matches_cloe_org_and_traces():
    mix = _mixing_matrices()
    scale_cuts = {key: [float(ELLS_EFF[0]), float(ELLS_EFF[-1])] for key in ALL_KEYS}
    base_settings = {
        "scale_cuts": scale_cuts,
        "ia_model": "NLA",
        "galaxy_bias_model": "per_bin",
        "include_rsd": False,
        "pk_redshifts": 40,
    }
    traced_settings = {
        **base_settings,
        "coupled_ell_nodes": {"dense_below": 50, "per_decade": 40},
    }

    data = {
        "ells": ELLS_EFF,
        "z_arr": Z_ARR,
        "dndz_pos": DNDZ,
        "dndz_she": DNDZ,
        "mixmat": mix,
        "cells": _zero_cells(),
        "cov": None,
    }
    like_ref = EuclidLikelihood_5x2pt(
        data=data,
        settings=base_settings,
        Background=CAMBBackground,
        LinPerturbations=TracedLinearPerturbations,
        NonLinPerturbations=CAMBNonLinearPerturbations,
        mode="coupled",
    )
    fid = _params()
    t_fid = np.asarray(like_ref.get_theory_vector_masked(fid))
    sigma = 0.05 * np.maximum(np.abs(t_fid), 1e-12)
    data["cov"] = np.diag(sigma ** 2)
    data["cells"] = _pack_cells(t_fid)

    like_ref = EuclidLikelihood_5x2pt(
        data=data,
        settings=base_settings,
        Background=CAMBBackground,
        LinPerturbations=TracedLinearPerturbations,
        NonLinPerturbations=CAMBNonLinearPerturbations,
        mode="coupled",
    )
    like_traced = EuclidLikelihood_5x2pt(
        data=data,
        settings=traced_settings,
        Background=TracedBackground,
        LinPerturbations=TracedLinearPerturbations,
        NonLinPerturbations=TracedNonLinearPerturbations,
        mode="coupled",
    )

    points = [
        fid,
        _params(H0=70.2, Omega_cdm0=0.235, As=1.95e-9, log10TAGN=8.1, AIA=0.8, dz_pos_1=-0.02),
        _params(H0=65.0, Omega_cdm0=0.285, As=2.25e-9, log10TAGN=7.5, AIA=0.2, dz_shear_2=0.02),
    ]
    for pt in points:
        t_ref = np.asarray(like_ref.get_theory_vector_masked(pt))
        t_tr = np.asarray(like_traced.get_theory_vector_masked(pt))
        max_dsigma = float(np.max(np.abs(t_tr - t_ref) / sigma))
        assert max_dsigma < 0.25, f"max |Delta| / sigma = {max_dsigma:.4f}"
        ll_ref = float(like_ref.loglike(pt))
        ll_tr = float(like_traced.loglike(pt))
        assert np.isfinite(ll_tr) and abs(ll_tr - ll_ref) / max(1.0, abs(ll_ref)) < 0.05

    # Verify jit and vmap tracing on the traced likelihood
    def eval_ll(as_val, a_ia):
        p = dict(fid)
        p["As"] = as_val
        p["AIA"] = a_ia
        return like_traced.loglike(p)

    single = float(jax.jit(eval_ll)(fid["As"], fid["AIA"]))
    batched = np.asarray(
        jax.jit(jax.vmap(eval_ll))(
            jnp.array([fid["As"], 1.95e-9]), jnp.array([fid["AIA"], 0.8])
        )
    )
    assert batched[0] == pytest.approx(single, rel=1e-5, abs=1e-5)
    assert np.all(np.isfinite(batched))
