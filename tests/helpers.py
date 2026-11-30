"""
Helpers including host stand-ins, models, components added from outside
and reference cosmologies.

Not a test file. ``conftest.py`` sets the environment before this imports
:mod:`discoeb`; the test folders import from here by name (``pythonpath`` in
``pyproject.toml``).
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from jax.typing import ArrayLike

import discoeb
from discoeb.components._component import (
    Component,
    Parameter,
    Species,
    State,
    contributes,
    derivative,
)
from discoeb.components.gravity import H100_SQ
from discoeb.components.recombination import ReionizationDepth
from discoeb.components.species import (
    CosmologicalConstant,
    Fluid,
    MassiveNeutrinos,
)
from discoeb.models import LCDM, LCDM_MNU, W0WACDM, W0WACDM_MNU
from discoeb.solver._kernel import parameter_layout

WIDEST_LAYOUT = parameter_layout(W0WACDM_MNU)
"""The parameter row of W0WACDM_MNU, whose columns are a superset of every
built-in model's: a host test may build any built-in model on it."""
PARAM_COLUMNS = WIDEST_LAYOUT.columns
N_PARAM = WIDEST_LAYOUT.n


def _cuda_available() -> bool:
    """Whether a kernel can launch here: numba-CUDA sees a GPU, or modax compiles for the CPU."""

    try:
        from modax import device

        return bool(device.available())
    except Exception:
        return False


# Host stand-ins for a build: an identity jit, numpy scratch arrays, float64.
HOST = dict(
    jit=lambda f: f,
    cuda=SimpleNamespace(
        local=SimpleNamespace(array=lambda shape, dtype: np.zeros(shape))
    ),
    float64=np.float64,
)

MODELS = {
    "flat-lcdm": LCDM,
    "dark-energy": W0WACDM,
    "massive-nu": LCDM_MNU.with_settings(NQMAX=3, LMAX_NU=8),
    # Blocks of unequal length: the hand-written Schur solver this replaced
    # could not take them.
    "ragged-blocks": W0WACDM_MNU.with_settings(
        LMAX_G=11, LMAX_POL=13, LMAX_NR=17, NQMAX=2, LMAX_NU=9
    ),
}


def cosmologies_of(model, params):
    """The cosmologies of parameter dictionaries: one for a dictionary, a list for a list.

    Through :meth:`Model.from_dict <discoeb.models.Model.from_dict>`, so a
    dictionary written for another model passes while its other keys keep
    their defaults. One in ``Omega_m``, ``Omega_b`` and ``H_0`` is converted
    first (:meth:`Model.physical_parameters
    <discoeb.models.Model.physical_parameters>`).
    """

    if not isinstance(params, dict):
        return [cosmologies_of(model, p) for p in params]
    if "Omega_m" in params:
        params = model.physical_parameters(params)
    return model.from_dict(params)


def physical(model, params) -> dict:
    """A dictionary in ``Omega_m``, ``Omega_b`` and ``H_0`` in the model's own parameters."""

    return model.physical_parameters(params)


def packed(model, cosmology, k):
    """``(params, y0)`` of one cosmology at the wave modes ``k``, as the kernel is launched with them."""

    from discoeb.models._model import _batch_of
    from discoeb.solver._kernel import _columns, _pack

    model, dicts = _batch_of(cosmology)
    columns = _columns(dicts, model)
    params, y0 = _pack(model.resolved(), (), tuple(np.asarray(k).tolist()), columns)
    return np.asarray(params), np.asarray(y0)


def model_parameters(model, cosmology) -> dict:
    """Every parameter of the model, derived ones included, for a cosmology or a dictionary of one."""

    from discoeb.solver._kernel import density_parameters

    if isinstance(cosmology, dict):
        cosmology = cosmologies_of(model, cosmology)
    return density_parameters(cosmology.to_dict(), xp=np, model=model)


def on_the_host(model, cosmology, *quantities, **base):
    """Quantities of the model's equations evaluated on the host in JAX, at ``base`` (``a=...``)."""

    import jax.numpy as jnp

    from discoeb.models._model import _host_equations

    values = model_parameters(model, cosmology)
    return _host_equations(model).evaluate(*quantities, math=jnp, **base, **values)


def state_index(model) -> dict[str, int]:
    """The perturbation state's indices by element name."""

    return {name: i for i, name in enumerate(model.state_names())}


class ConstantThermalHistory(Component):
    """A thermal history frozen at one epoch, standing in for the recombination block.

    The defaults are a realistic epoch; a test that differences the
    right-hand side passes channels of order one, since at ``cs2 ~ 1e-8`` or
    ``a ~ 1e-3`` the baryon pressure and the dark-energy density fall below
    the rounding of the rest of the row.
    """

    def __init__(self, a=1e-3, opacity=50.0, cs2=1e-8):
        self.a = lambda: a
        self.opacity = lambda: opacity
        self.cs2 = lambda: cs2


# --- One component listed several times, each copy under a name of its own.


X, Y = Fluid.named("x"), Fluid.named("y")


LCDM_XY = LCDM.add(X, Y, name="LCDM+x+y")


COSMOLOGY = {
    "Omega_m": (0.02238280 + 0.1201075) / 0.6732117**2,
    "Omega_b": 0.02238280 / 0.6732117**2,
    "A_s": 2.100549e-9,
    "n_s": 0.9660499,
    "H_0": 67.32117,
    "T_cmb": 2.7255,
    "Y_He": 0.2454006,
    "N_eff": 3.046,
}


# --- The Einstein-Boltzmann component model, on the host.


def build_rhs(cosmology_model):
    model = cosmology_model.build(ConstantThermalHistory())
    return model, model.build(PARAM_COLUMNS, **HOST)


# --- The Jacobian sparsity pattern, and what modax's analysis makes of it.


def nvar(model) -> int:
    return len(model.state_names())


def entries(pattern) -> set[tuple[int, int]]:
    return {(int(r), int(c)) for r, c in pattern}


def structure(model):
    """``(core, tails)``: the free-streaming tails above the octupole (``E_2`` for the E-modes), the rest core."""
    ix = state_index(model)
    tails = [
        [ix[f"F_{ell}"] for ell in range(3, model.setting("LMAX_G") + 1)],
        [ix[f"E_{i}"] for i in range(1, model.setting("LMAX_POL") - 1)],
        [ix[f"N_{ell}"] for ell in range(3, model.setting("LMAX_NR") + 1)],
    ]
    if model.has(MassiveNeutrinos):
        for q in range(model.setting("NQMAX")):
            lmax = model.setting("LMAX_NU")
            tails.append([ix[f"psi_{q}_{ell}"] for ell in range(3, lmax + 1)])
    in_tail = {i for tail in tails for i in tail}
    return [i for i in range(nvar(model)) if i not in in_tail], tails


def dense_core_pattern(model) -> set[tuple[int, int]]:
    """The pattern the states used to declare: a dense core, tridiagonal tails hanging off it."""
    core, tails = structure(model)
    found = {(r, c) for r in core for c in core}
    for tail in tails:
        parent = tail[0] - 1
        for i, idx in enumerate(tail):
            found.add((idx, idx))
            if i:
                found.add((idx, tail[i - 1]))
            if i + 1 < len(tail):
                found.add((idx, tail[i + 1]))
        found |= {(tail[0], parent), (parent, tail[0])}
    return found


def diagonal(model) -> set[tuple[int, int]]:
    return {(i, i) for i in range(nvar(model))}


# --- A species with a parameter of its own, added without touching the package.


class SecondDarkMatter(Species):
    """Pressureless and at rest in synchronous gauge, like CDM: ``delta_x' = -h' / 2``."""

    delta_x = State(initial=lambda F: 0.75 * F[0])

    omega_x: ArrayLike = Parameter(0.0)

    @classmethod
    def check(cls, omega_x):
        if omega_x < 0.0:
            raise ValueError(f"omega_x = {omega_x} must not be negative")

    def rho_x(self, omega_x, a):
        inv_a = 1.0 / a
        return omega_x * inv_a * inv_a * inv_a

    @contributes("rho")
    def rho(self, rho_x):
        return rho_x

    @contributes("rho_matter")
    def rho_matter(self, rho_x):
        """It is matter to the growing mode's initial conditions."""
        return rho_x

    @contributes("delta_rho")
    def delta_rho(self, rho_x, delta_x):
        return rho_x * delta_x

    @derivative("delta_x")
    def d_delta_x(self, h_prime):
        return -0.5 * h_prime


LCDM_X = LCDM.add(SecondDarkMatter, name="LCDM+x")


LCDM_REIO = LCDM.add(ReionizationDepth, name="LCDM+reio")
"""LCDM with the reionization depth as a state: ``tau_reio`` and the ``z_re`` derivative."""


OMEGA_X = 0.08


def _split(cosmology, omega_x=OMEGA_X):
    """The same universe with ``omega_x`` of its cold dark matter in the second fluid."""

    return {**cosmology, "Omega_m": cosmology["Omega_m"] - omega_x, "Omega_x": omega_x}


# --- A background state added from outside: the equations split the blocks themselves.


class CosmicTime(Component):
    """The cosmic time ``t`` in Mpc: ``dt / dtau = a``."""

    t = State()

    @derivative("t")
    def d_t(self, a):
        return a


LCDM_T = LCDM.add(CosmicTime, name="LCDM+t")


LCDM_OUTSIDE = LCDM.add(SecondDarkMatter, Y, CosmicTime, name="LCDM+x+y+t")
"""Every kind of component a user adds, in one model and so one kernel: a
species with a parameter of its own, a named copy of a built-in one and a
background state."""


# --- A scalar field from outside the package: background states, and a budget closed by shooting.


class Quintessence(Species):
    """``phi'' + 2 aH phi' + 3 H100^2 a^2 V_phi = 0`` and its synchronous-gauge perturbation.

    The potential ``V`` is a density in units of ``omega``, and the field's
    density is ``phi'^2 / (6 H100^2 a^2) + V``. The perturbation obeys
    ``dphi'' + 2 aH dphi' + (k^2 + 3 H100^2 a^2 V_phiphi) dphi = -h' phi' /
    2``. The field starts frozen.
    """

    phi = State()
    phidot = State()
    dphi = State()
    ddphi = State()

    lam: ArrayLike = Parameter(0.0)
    V0: ArrayLike = Parameter()  # in units of omega, as omega_de

    def V(self, V0, lam, phi):
        return V0 * math.exp(-lam * phi)

    def V_phi(self, V, lam):
        return -lam * V

    def V_phiphi(self, V, lam):
        return lam * lam * V

    def kinetic(self, phidot, a):
        return phidot * phidot / (6.0 * H100_SQ * a * a)

    @contributes("rho")
    def rho(self, kinetic, V):
        return kinetic + V

    @contributes("pressure")
    def pressure(self, kinetic, V):
        return kinetic - V

    @contributes("delta_rho")
    def delta_rho(self, phidot, ddphi, a, V_phi, dphi):
        return phidot * ddphi / (3.0 * H100_SQ * a * a) + V_phi * dphi

    @contributes("momentum")
    def momentum(self, k, phidot, dphi, a):
        return k * k * phidot * dphi / (3.0 * H100_SQ * a * a)

    @derivative("phi")
    def d_phi(self, phidot):
        return phidot

    @derivative("phidot")
    def d_phidot(self, phidot, aH, a, V_phi):
        return -2.0 * aH * phidot - 3.0 * H100_SQ * a * a * V_phi

    @derivative("dphi")
    def d_dphi(self, ddphi):
        return ddphi

    @derivative("ddphi")
    def d_ddphi(self, ddphi, dphi, aH, k, a, V_phiphi, h_prime, phidot):
        return (
            -2.0 * aH * ddphi
            - (k * k + 3.0 * H100_SQ * a * a * V_phiphi) * dphi
            - 0.5 * h_prime * phidot
        )


QCDM = LCDM.swap(CosmologicalConstant, Quintessence, name="QCDM")


QCDM_COSMOLOGY = {
    "Omega_m": (0.02238280 + 0.1201075) / 0.6732117**2,
    "Omega_b": 0.02238280 / 0.6732117**2,
    "A_s": 2.100549e-9,
    "n_s": 0.9660499,
    "k_p": 0.05,
    "H_0": 67.32117,
    "T_cmb": 2.7255,
    "Y_He": 0.2454006,
    "N_eff": 3.046,
}
"""The LCDM cosmology the field's are made from (:func:`qcdm_parameters`)."""


LAM = 1.0


def qcdm_parameters(lam=0.0, V0=None):
    """QCDM's own parameters: LCDM's, with the potential's height ``V0`` for the dark-energy density.

    By default ``V0`` is that LCDM's ``omega_de``, so a flat potential (``lam =
    0``) is the same universe. No budget closes: a rolling field's Hubble
    constant comes out of the solve.
    """

    lcdm = LCDM.physical_parameters(QCDM_COSMOLOGY)
    omega_de = lcdm.pop("omega_de")
    return {**lcdm, "lam": lam, "V0": omega_de if V0 is None else V0}


# --- GPU perturbation solves against CLASS: the matter power spectrum and its derivatives.


REFERENCE_COSMOLOGY = {
    "Omega_m": (0.02238280 + 0.1201075) / 0.6732117**2,
    "Omega_b": 0.02238280 / 0.6732117**2,
    "w_DE_0": -1.0,
    "w_DE_a": 0.0,
    "cs2_DE": 1.0,
    "Omega_k": 0.0,
    "A_s": 2.100549e-9,
    "n_s": 0.9660499,
    "H_0": 67.32117,
    "T_cmb": 2.7255,
    "Y_He": 0.2454006,
    "N_eff": 3.046,
    "k_p": 0.05,
}


MATTER_POWER_K = np.geomspace(1.0e-4, 1.0, 128, dtype=np.float64)


# --- The kernels the GPU tests share.
#
# modax compiles a kernel per (model, kept names, sensitivity columns, LU
# precision), 35 s to several minutes each, and that is where a GPU run's
# time goes. So every GPU test keeps one of the two sets below (a model with
# states of its own appends them): PK_KEEP, which every derivative test
# keeps, and DIAG_KEEP. The save times do not enter the kernel.
# ``test_the_suite_stays_within_its_kernel_budget`` counts the kernels.

PK_KEEP = ("delta_c", "delta_b")
"""What ``P(k)`` reads, and the only names a derivative test keeps."""

DIAG_KEEP = (
    "tau",
    "xe",
    "Tmat",
    "cs2",
    "opacity",
    "kappa",
    *PK_KEEP,
    "F_2",
    "N_15",
    "R",
    "alpha",
    "aH",
)
"""What every other GPU test reads of a solve: the thermal history, the
contrasts, one multipole of each massless hierarchy and the metric's
quantities."""

DIAG_A = np.geomspace(discoeb.A_START, 1.0, 2000)
"""The scale factors every solve that keeps :data:`DIAG_KEEP` saves at, from
the start to today. A test that needs fewer reads a part of the result, and
one whose grid must start after ``A_START`` passes ``DIAG_A[1:]``, to which
``solve_eb`` adds the start: 2000 saves either way."""

REIO_KEEP = (*DIAG_KEEP, "kappa_reio")
"""``DIAG_KEEP`` of :data:`LCDM_REIO`, with ``tau_reio``."""

OUTSIDE_KEEP = (*DIAG_KEEP, "delta_x", "y_delta", "t")
"""``DIAG_KEEP`` of :data:`LCDM_OUTSIDE`, with the states it adds."""

QCDM_KEEP = (*PK_KEEP, "aH", "phi", "phidot")
"""What the scalar-field test reads of :data:`QCDM`."""

KERNELS_BUILT: list[str] = []
"""The test that built each kernel of this process (:func:`count_kernels`)."""


def count_kernels():
    """Record in :data:`KERNELS_BUILT` every kernel modax builds from here on.

    modax builds a kernel once per process and set of options, whether numba
    then compiles it or loads it from the disk cache: a miss of its cached
    builders, ``make_graph_kernel`` (DISCO-EB's two blocks) and
    ``make_generated_kernel`` (a single system). The count therefore does not
    depend on the cache. Without those private builders nothing is counted
    and the budget test skips.
    """

    import os

    try:
        import modax._generated as generated
        import modax._solve as solve

        builders = {
            "make_graph_kernel": generated.make_graph_kernel,
            "make_generated_kernel": generated.make_generated_kernel,
        }
        for build in builders.values():
            build.cache_info  # noqa: B018 -- a functools.cache, which the count reads
    except (ImportError, AttributeError):
        return False
    if getattr(builders["make_graph_kernel"], "counting", False):
        return True

    def counted(build):
        def counting(*args, **kwargs):
            before = build.cache_info().misses
            out = build(*args, **kwargs)
            if build.cache_info().misses > before:
                KERNELS_BUILT.append(
                    os.environ.get("PYTEST_CURRENT_TEST", "?").split(" ")[0]
                )
            return out

        counting.counting = True
        counting.cache_info, counting.cache_clear = build.cache_info, build.cache_clear
        return counting

    for name, build in builders.items():
        setattr(generated, name, counted(build))
        if hasattr(solve, name):
            setattr(solve, name, getattr(generated, name))
    return True


def cap_columns(monkeypatch, columns, model=LCDM):
    """Let a thread of ``model`` integrate at most ``columns`` sensitivity columns.

    A derivative in more variables then runs in groups of that width, the
    last padded, each in a thread of its own on the ``columns``-wide
    kernel: the same code as
    the default width (five for LCDM), whose kernel takes minutes to compile.
    """

    from discoeb.solver import _kernel

    nvar = _kernel.joint_model(model).nvar
    monkeypatch.setattr(_kernel, "MAX_SENSITIVITY_STATE", (columns + 1) * nvar)


def class_subset(cosmologies, most=8):
    """The indices of at most ``most`` evenly spaced cosmologies, the two ends among them."""

    n = len(cosmologies)
    return sorted(set(np.linspace(0, n - 1, min(n, most)).round().astype(int).tolist()))


BATCH_SIZE_CASES = [pytest.param(1, id="N1"), pytest.param(128, id="N128")]


def _perturbed_cosmologies(n):
    """Return deterministic nearby flat LCDM parameter dictionaries."""

    if n == 1:
        return [REFERENCE_COSMOLOGY.copy()]
    phase = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    cosmologies = []
    for ph in phase:
        param = REFERENCE_COSMOLOGY.copy()
        omega_b_h2 = 0.02238280 * (1.0 + 0.006 * ph)
        omega_c_h2 = 0.1201075 * (1.0 - 0.008 * ph)
        h = 0.6732117 * (1.0 + 0.004 * np.sin(np.pi * ph))
        param.update(
            {
                "Omega_m": (omega_b_h2 + omega_c_h2) / h**2,
                "Omega_b": omega_b_h2 / h**2,
                "H_0": 100.0 * h,
                "Y_He": REFERENCE_COSMOLOGY["Y_He"]
                * (1.0 + 0.003 * np.cos(0.5 * np.pi * ph)),
                "T_cmb": REFERENCE_COSMOLOGY["T_cmb"] * (1.0 + 0.0015 * ph),
                "N_eff": REFERENCE_COSMOLOGY["N_eff"]
                * (1.0 + 0.002 * np.sin(2.0 * np.pi * ph)),
            }
        )
        cosmologies.append(param)
    return cosmologies


def _class_base(param):
    """The CLASS settings of a flat, massless-neutrino ``param``, shared by every CLASS reference."""

    h = param["H_0"] / 100.0
    return {
        "h": h,
        "omega_b": param["Omega_b"] * h**2,
        "omega_cdm": (param["Omega_m"] - param["Omega_b"]) * h**2,
        "T_cmb": param["T_cmb"],
        "YHe": param["Y_He"],
        "N_ur": param["N_eff"],
        "N_ncdm": 0,
        "Omega_k": 0.0,
    }


def by_name(values, keep):
    """Split ``solve_eb``'s values into ``{name: (n_cosmologies, n_k, n_tau)}``."""
    return dict(zip(keep, np.moveaxis(np.asarray(values), 1, 0)))


def _matter_power(k_values, batch, a=1.0, keep=PK_KEEP, **options):
    """``P(k)`` of a cosmology or a list of them as a user computes it: ``solve_eb``, then the spectrum.

    At the scale factor ``a``, today by default, or at the last of the
    scale factors ``a``. ``keep`` is the names the solve keeps,
    :data:`PK_KEEP` among them: a model whose other tests keep more passes
    theirs, and their save times, and shares their kernel.
    """

    import jax
    import jax.numpy as jnp

    from discoeb.models import Model
    from discoeb.observables.power_spectrum import (
        matter_power_spectrum,
    )
    from discoeb.solver._solver import solve_eb

    cosmologies = [batch] if isinstance(batch, Model) else list(batch)
    options.setdefault("thermo_weight", 0.1)
    values = solve_eb(batch, k_values, np.atleast_1d(a), keep=keep, **options)
    today = {name: values[:, keep.index(name), :, -1] for name in PK_KEEP}
    params = {
        key: jnp.stack([jnp.asarray(getattr(c, key)) for c in cosmologies])
        for key in ("omega_c", "omega_b", "A_s", "n_s", "k_p")
    }
    batched = jax.vmap(matter_power_spectrum, in_axes=(None,))
    return batched(k_values, **today, **params)


def _solve_batch(model, cosmologies, k_values, a_save=None, **options):
    """Solve a batch of cosmologies at ``k_values``: ``(solution, prepared, k_sorted)``.

    ``solution`` is the perturbations' outputs of
    :func:`~discoeb.solver._kernel._launch`, which takes ``options``, with
    the joint history ``(n_traj, n_save, nvar)`` first: every trajectory's
    perturbations and its cosmology's background beside them. Rows go
    ``k_idx * n_cosmo + cosmology_idx`` over the ascending ``k_sorted``.
    ``a_save`` defaults to the two endpoints, ``A_START`` and 1.
    """

    import jax.numpy as jnp

    from discoeb.models._model import _batch_of
    from discoeb.solver import _kernel

    prepared = _kernel._prepare_solve(model, _batch_of(cosmologies)[1], k_values)
    a_save = [_kernel.A_START, 1.0] if a_save is None else a_save
    options = {
        "rtol": _kernel.PERTURB_RTOL,
        "atol": _kernel.PERTURB_ATOL,
        "first_step": _kernel.PERTURB_FIRST_STEP,
        "max_steps": _kernel.PERTURB_MAX_STEPS,
        **options,
    }
    background, out = _kernel._launch(
        prepared,
        prepared.params,
        prepared.y0,
        jnp.asarray(a_save, dtype=jnp.float64),
        background_history=True,
        **options,
    )
    # the background states are the joint state's last
    history = background[0] if isinstance(background, tuple) else background
    if not options.get("save_history", True):
        history = history[:, -1:]
    n_k = len(prepared.k_sorted)
    joint = jnp.concatenate((out[0], jnp.tile(history, (n_k, 1, 1))), axis=-1)
    solution = (joint, *out[1:])
    return solution[0] if len(solution) == 1 else solution, prepared, prepared.k_sorted


# The parameters of the densities, which the derivative tests below have
# always covered. The others have a test each (test_more_parameters_*).
DENSITY_PARAMETERS = ("Omega_m", "Omega_b", "H_0", "T_cmb", "N_eff")


SOLVE_EB_K = MATTER_POWER_K[::16][::-1]  # descending, to exercise the reordering


# The parameters beyond the densities': (model, fiducial changes, P(k) step,
# kept names). The comparison differences converged solves (rtol = atol =
# 1e-6): the solve is not smooth in the parameters below ~1e-6 of a value,
# so the differences' noise falls as 1 / step (measured for Y_He,
# 2026-11-13). Omega_k is LCDM's own, on the kernels the fast suite builds;
# the others need a model of their own and are slow.
MORE_PARAMETERS = {
    "w_DE_0": ("W0WACDM", {"w_DE_0": -0.9, "w_DE_a": 0.1}, 9.0e-3, PK_KEEP),
    "w_DE_a": ("W0WACDM", {"w_DE_0": -0.9, "w_DE_a": 0.1}, 4.0e-3, PK_KEEP),
    "Omega_k": ("LCDM", {"Omega_k": 0.02}, 2.0e-3, PK_KEEP),
    "m_nu": (
        "LCDM_MNU",
        {"N_mnu": 1.0, "m_nu": 0.1, "N_eff": 2.0328},
        4.0e-3,
        PK_KEEP,
    ),
    # z_re moves sum P(k) by 1.4e-5 of itself per unit: a step of 0.05 sits
    # in the converged solve's noise (2026-11-16)
    "z_re": ("LCDM_REIO", {"z_re": 7.67}, 1.0, REIO_KEEP),
}

MORE_PARAMETER_CASES = [
    pytest.param(name, marks=() if name == "Omega_k" else pytest.mark.slow)
    for name in MORE_PARAMETERS
]


def _more_parameter_case(name):
    """``(model, cosmology, step, keep)`` of one of :data:`MORE_PARAMETERS`."""

    import discoeb.models as models

    model_name, changes, step, keep = MORE_PARAMETERS[name]
    cosmology = {**REFERENCE_COSMOLOGY, **changes}
    model = globals().get(model_name) or getattr(models, model_name)
    return model, cosmology, step, keep


def ty_executable() -> str | None:
    """The ty beside this interpreter (the dev group), else the one on the path."""
    import shutil
    import sys
    from pathlib import Path

    beside = Path(sys.executable).parent / "ty"
    return str(beside) if beside.exists() else shutil.which("ty")


def ty_errors(code: str, tmp_path) -> tuple[set[tuple[int, str]], str]:
    """``{(line, rule)}`` of the errors ty reports in ``code``, and its output."""
    import subprocess
    import sys

    user = tmp_path / "user.py"
    user.write_text(code)
    result = subprocess.run(
        [
            str(ty_executable()),
            "check",
            "--python",
            sys.executable,
            # the package under test, wherever it was imported from
            "--extra-search-path",
            str(Path(discoeb.__file__).parents[1]),
            "--output-format",
            "concise",
            str(user),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    errors = [line for line in result.stdout.splitlines() if "error[" in line]
    found = {(int(e.split(":")[1]), e.split("error[")[1].split("]")[0]) for e in errors}
    return found, result.stdout
