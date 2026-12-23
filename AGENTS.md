# AGENTS.md

This file provides guidance to coding agents working in this repository.

## Project Overview

DISCO-EB is a differentiable linear Einstein-Boltzmann solver for cosmology,
part of the DISCO-DJ framework (DIfferentiable Simulations for COsmology,
Done with Jax). It builds the Einstein-Boltzmann equations of a model from
components, solves them for batches of cosmologies and wave modes as one
modax GPU kernel beside JAX, and returns named quantities at chosen scale
factors, differentiable in every cosmological parameter. The package computes
the linear matter power spectrum. The CMB spectra live in DISCO-CMB
(`~/git/DISCO-CMB`, package `discocmb`).

- Models: flat or curved LCDM, a CPL dark-energy fluid (`w_DE_0`, `w_DE_a`),
  massive neutrinos of one mass or several (named `MassiveNeutrinos`
  copies) and reionization, and models assembled from components.
- The recombination history is RECFAST, solved in the same kernel.
- Derivatives come from modax's forward sensitivities (`jax.jvp`,
  `jax.jacfwd`), and reverse mode transposes them.

**Citation:** Hahn et al. 2024 [arXiv:2311.03291](https://arxiv.org/abs/2311.03291)

## Commands

```bash
# Install the project environment (uses uv). The CUDA extra gives JAX's GPU
# build, and a plain `uv sync` removes it again.
uv sync --extra cuda13  # or --extra cuda12

# Host-only tests, in parallel over the cores (JAX stays on the CPU)
uv run pytest tests -m "not gpu" -n auto

# Run the tests (they need a GPU). -rs lists skips: without `classy` (dev
# group) the CLASS comparisons skip after their benchmark round, which reads
# like a pass in -q output.
uv run pytest tests -rs
uv run pytest "tests/test_observables.py::test_matter_power_spectrum_matches_class[N128]" -v

# The entry point, a notebook: P(k) of a batch of LCDM cosmologies, solved
# and timed. This reruns it and stores its outputs, which the docs show
uv run jupyter execute --inplace examples/batched_power_spectra.ipynb

# Run with coverage, as CI does
uv run pytest tests --cov --cov-report=term-missing

# Format and lint
uv run ruff format
uv run ruff check --fix

# Type check (scoped to src/discoeb by [tool.ty.src] in pyproject.toml)
uv run ty check

# Install the pre-commit hooks once. They then run the three checks above on
# every commit, and conventional-pre-commit checks every commit message
# against Conventional Commits (`feat: ...`, `fix(scope): ...`, `perf: ...`).
uv run pre-commit install
uv run pre-commit run --all-files

# Docs (Sphinx + MyST + autodoc, sphinx-book-theme), in their OWN environment:
# the project with its CPU dependencies plus the docs group.
export UV_PROJECT_ENVIRONMENT=.venv-docs
uv sync --no-default-groups --group docs
uv run --no-sync sphinx-autobuild docs docs/_build/html  # live preview
uv run --no-sync sphinx-build -W docs docs/_build/html   # as CI builds it
```

Requires Python >= 3.10 (`.python-version` pins 3.13). modax-solvers and
numba-enzyme-cuda come from PyPI, modax at 0.7.0 or later, the first
release with everything the solver uses. To develop against a modax checkout,
`uv pip install --no-deps -e ../modax`, which the next `uv sync` undoes. Never
replace `site-packages/numba_enzyme` by a
symlink into a checkout, since a later sync uninstalls through it.
numba-enzyme-cuda's CPU-only cap on numba and llvmlite is lifted by
`override-dependencies`, since the project's environment uses the CUDA
backend.

The solve also runs on the CPU, through modax's CPU target
(`MODAX_TARGET=cpu`, or no numba-CUDA installed). Its Enzyme derivatives
need the capped versions, so that environment is made apart from the
project's, `--no-config` keeping the override out of it:

```bash
export UV_PROJECT_ENVIRONMENT=.venv-cpu
uv sync
uv pip install --no-config --python .venv-cpu/bin/python \
    "numba==0.61.2" "llvmlite==0.44.0" "numpy==2.2.6"
MODAX_TARGET=cpu JAX_PLATFORMS=cpu uv run --no-sync pytest tests -rs
```

With a newer numba Enzyme cannot run, and modax's CPU target has no other
derivatives: the solve raises an error that names the pins. On that
target the kernels are plain numba in single precision, as on a GPU, and
modax's Enzyme sweeps differentiate in double and round. The device names
of a provider (`_component._device_names`) come from `modax.device`. The
tests marked
`gpu` run there too, since `tests/helpers._cuda_available` asks
`modax.device.available()`. `modax.device` and `modax.target` come with
modax's CPU target, which is on modax's `cpu-amd` branch until a release
carries it: `uv pip install --no-config --no-deps -e ../modax` with that
branch checked out.

The same branch has modax's HIP target for AMD GPUs, through `numba.hip`
(`MODAX_TARGET=hip`). Nothing in this package names it: the kernels take
`cuda` and the real type from `modax.device`, and `modax()` sets single
precision there as on every target. The test suite passes on an MI300X
(`gfx942`), where P(k) has the value an NVIDIA GPU and the CPU give. One
test differs there: two kernels do not integrate bit for bit alike in
float32, so `test_solve_eb_keeps_what_the_history_holds` compares them to
1e-2 of a quantity's largest value. An AMD environment leaves NVIDIA's
`cuda-bindings` out (modax's `docs/usage/amd.md`), so it is made apart
from the project's, as the CPU one is.

Tests use `pytest-benchmark`. The spectrum benchmarks time a *fresh* batch
after warming up on a distinct one, so the thermal history is included, as in
an inference iteration. `--benchmark-disable` makes `benchmark.pedantic` run
only the warm-up batch, which breaks those tests.

## CI

Five workflows, all in `.github/workflows/`, structured as in modax:

- **`lint.yml`**: `ruff format --check` and `ruff check` on every push to
  `main` and every pull request. The ruff version is pinned in the
  workflow's `env` and as the `rev` in `.pre-commit-config.yaml`. Bump the
  two together.
- **`types.yml`**: `ty check` with the project installed without the dev
  group, ty from `uvx`, pinned like ruff.
- **`tests.yml`**: `pytest --cov` on the runner named by the repository
  variable `GPU_RUNNER`. Unset, the job falls back to `ubuntu-latest`, where
  `conftest.py` skips every test marked `gpu`. On a push to `main`
  it writes the coverage percentage to the gist named by `COVERAGE_GIST_ID`
  (modax's gist, file `discoeb-coverage.json`) with the secret `GIST_TOKEN`.
- **`docs.yml`**: builds `docs/` with `sphinx-build -W` and publishes it to
  GitHub Pages (https://cosmo-sims.github.io/DISCO-EB/).
- **`publish.yml`**: python-semantic-release reads the Conventional Commits
  since the last `v*` tag. A `feat`, `fix`, `perf` or breaking change bumps
  `version`, updates `CHANGELOG.md` and `uv.lock`, tags, builds and uploads
  to PyPI (`disco-eb`, imported as `discoeb`) by trusted publishing. Do not
  bump `version` by hand. It runs in `cosmo-sims/DISCO-EB` only (`if:
  github.repository == ...`), so a push to a fork's `main` releases nothing.

The docs pages pull the overview, installation, quickstart, development,
citation and license from `README.md` between `<!-- start:... -->` markers,
so edit those there. Keep the prose short, active and plain. The site has
`index.md` (Quickstart), `motivations.md`, `design.md`, `development.md`,
`acknowledgement.md`, then `usage/` (`models`, `cosmologies`, `solving`,
`derivatives`, `approximations`), the example notebooks, and `api/` with one
autodoc page per source folder. A docstring's equations are `.. math::`
blocks in a raw string: a literal spanning two lines fails the `-W` build.

## Code Architecture

### Layout and interface

The package (`discoeb/__init__.py`) is the API DISCO-CMB uses, and DISCO-CMB
imports from `discoeb` and nothing else. This package never imports DISCO-CMB
(`tests/test_init.py`). DISCO-CMB relies on `solve_eb(cosmologies, k, a,
extra=components, keep=names, error_weights=...)`,
`derived_parameters`, `state_names`, `joint_model`, `A_START`, `H100` and
`Component`. A CMB change that seems to need a private name should add to
`__init__.py` instead, and changing `__init__.py` means running DISCO-CMB's
tests too.

`src/discoeb/` has four folders that import each other in one direction,
`components` <- `models` <- `solver`, with `observables` importing none. Each
folder's `__init__.py` re-exports its public names, and a module with a
leading underscore is private: import from the folder (`from
discoeb.components import Component, State`, `from discoeb.solver import
solve_eb`).

### components/_component.py: equations from components

- A `Component` declares, as class attributes, its settings (`LMAX_G =
  Setting(15)`), states (`eta = State()`, `F = State(lambda self:
  self.LMAX_G + 1, initial=_F_initial)`), parameters (`omega_c: ArrayLike =
  Parameter()`, the annotation required so a type checker sees the model's
  constructor argument) and sums (`rho = Sum()`, declared by the component
  that reads it). Its methods are providers: each provides the quantity it
  is named after, and its parameter names after `self` are the quantities it
  reads. Every name resolves by dependency injection over the model.
- `@derivative("x")` marks a contribution to the rate of the state `x`, and
  `@contributes("rho", "rho_radiation")` one to sums. Each contribution has
  a name of its own with a species suffix (`delta_rho_b`, `euler_b`). A
  contribution to sums also provides the quantity it is named after, unless
  that name is a sum, so `rho_c` is both a quantity and a term of `rho`. A
  method named `d_<state>` or after a sum without its decorator raises
  `TypeError`. A vector state's contribution fills the parameter `output`, a
  scalar's is returned, and several components may write one state. A scalar
  state's rate is itself a quantity, `d_<state>`.
- A state's `initial` is resolved like a provider, from `k`, the time, the
  background densities, other states' initial values and host-evaluable
  providers (`Equations.initial_state`, which records into `_Filled` and so
  traces under `jit`).
- Settings load `DISCO_<NAME>` from the environment when the class is
  created, and a constructor keyword, a model's class keyword or
  `Model.with_settings` overrides them. A provider reads a setting or any
  other public numeric attribute as `self.NQMAX`, `self.weight[i]`: on the
  device `self` is `Component.device_self()`, a named tuple the optimiser
  folds, so `range(self.NQMAX)` unrolls like a literal.
- `Equations.hoisted(parameters)` finds the quantities that read parameters
  and nothing else (`K`, `omega_g`, `omega_ur`, `fHe`, `akthom`, `Nnow`, and
  `omega_nu_flavour`, `amnu`, `massive` with massive neutrinos). The host
  evaluates them once per cosmology with `Equations.evaluate(..., math=jnp)`,
  so such a method must run under `jax.numpy`: no branch on a value, no
  `cuda.local.array`. `Equations.frontier(parameters)` lists the parameters
  and hoisted quantities that a provider running in the kernel reads: the
  columns of the parameter row.
- `Equations.sparsity()` traces the Jacobian's pattern through the providers
  (`_TracedValues`, values carrying the state elements they depend on). A
  provider with no state-dependent input does not run. A branch on a traced
  value makes the provider read all its inputs, a superset, so write
  state-dependent providers branch-free where the pattern matters. The trace
  also finds the split: `stages()` returns the states whose rates read
  neither `k` nor a state that does (the background) and the rest, and
  `published()` the fewest quantities that separate them, a minimum vertex
  cut (`("tau", "opacity", "cs2")` for the built-in models).
- `Equations.build(params, states=, quantities=)` generates the right-hand
  side `rhs(y, t, p)` (with `q` for given quantities) as Python source: the
  states read into locals, the providers called in dependency order, the
  rates returned as a tuple and divided by the clock. Each provider is
  compiled with `cuda.jit(device=True)`, its globals rebound: the
  placeholders `cuda` and `float64` (the working precision), `math`, and the
  plain helpers it calls, compiled the same way. `build_function(outputs,
  inputs=, params=, states=)` generates a device function returning a tuple
  of quantities or state elements, the save hooks' building block. Loops
  over multipoles are ordinary loops, which numba-enzyme's `O3` pre-pass
  unrolls. A local array's size must be a literal.
- `Component.named("x")` is a cached subclass whose states, parameters and
  quantities carry the prefix `x_`, so a model may list one component
  several times (`LCDM.add(Fluid.named("dr"), name=...)`). Settings are
  shared, and a sum keeps its name.
- A subclass that declares a base's parameter again replaces the
  declaration in the base's place (`Component.declared_parameters`), and a
  named copy keeps the new default: `docs/usage/models.md`'s dark
  radiation is a `Fluid` with `w = cs2 = 1/3`. Until 2026-12-21 the base's
  declaration won, and the fluid came out cold.

### components/species.py, gravity.py, interactions.py: the equations

- Ma & Bertschinger's synchronous-gauge variables: `eta`, `h_prime`,
  `alpha`, `delta_c`, `delta_b`, `theta_b`, the photon hierarchy `F` (`F_0 =
  delta_g`, `F_1 = 4 theta_g / 3k`, `F_2 = 2 sigma_g`), `E`, the neutrinos'
  `N` and the massive neutrinos' `psi[bin, l]`. The normalisation is `R = 1`
  (`eta = -1`) at the start.
- A density is a physical density parameter, `omega_i(a) = rho_i(a) /
  rho_100`, so a species' value today is its parameter and no `H_0` enters
  the kernel. `Background.four_pi_G_a2 = 1.5 H100^2 a^2` turns one into
  1/Mpc^2. `H_0` is `aH(a = 1)` (`Model.H_0`).
- The sums live on their readers: `rho` and `pressure` on `Background`,
  `delta_rho`, `momentum`, `stress` and `delta_rho_streaming` on `Metric`
  (DISCO-CMB's Weyl potential reads the last two), and `rho_matter`,
  `rho_radiation` and `rho_free_streaming` on `AdiabaticMode`, whose ratios
  set the initial conditions, so a new species enters them by contributing
  its density.
- Gravity components (`Background`, `Metric`, `Curvature`) provide `aH`,
  `h_prime` and `alpha`, which the species read. Another theory replaces
  them (`LCDM.swap(Background, Other, name=...)`). `ColdDarkMatter.fixes_gauge`
  states the synchronous gauge's condition, and a model without such a
  species raises.
- `MassiveNeutrinos` is `N_mnu` flavours of one mass `m_nu`, one flavour
  by default. Neutrinos of several masses are named copies:
  `LCDM.add(*(MassiveNeutrinos.named(f"nu{i}") for i in (1, 2, 3)),
  name=...)`, each with `nu<i>_m_nu`, `nu<i>_N_mnu` and bins `nu<i>_psi`
  (48 states a species). The copies are independent, keep scalar hoisted
  quantities (`nu1_amnu`) and may be subclasses. Three species give 199
  joint states, so a thread holds one sensitivity column. Against CLASS's
  three `ncdm` species `P_cb` is within 2.3e-3, and the split's effect
  agrees to 5.4e-4 (2026-12-11).
- `RadiationStreaming` is CLASS's radiation streaming approximation (`RSA`,
  `RSA_K_TAU`, `RSA_KAPPA_TAU`, `RSA_A_LATCH`). Each streaming species reads
  `rsa` and contributes to `delta_rho_streaming`. `NoRadiationStreaming`
  replaces it for a theory whose constraints the streaming solution does not
  know.
- Truncations are settings: `LMAX_G`, `LMAX_POL` (`Photons`), `LMAX_NR`
  (`MasslessNeutrinos`), `LMAX_NU` and `NQMAX` (`MassiveNeutrinos`), at
  least 3 for every hierarchy. The free-streaming tail is one helper,
  `stream`. `ThomsonScattering` (an `Interaction`, which owns no state)
  adds the drag, the polarization source and the damping.
- A state declares its weight in the error norm, `State(...,
  error_weight=)`, one by default. `Equations.error_weights()` gives them,
  `_error_weights` starts from them, and a state a launch's
  `error_weights` does not name keeps its own. The massive-neutrino bins
  `psi` declare zero: they stream freely to today, and resolving their
  monopoles doubled the steps (2026-11-28, 64 `LCDM_MNU` cosmologies with
  `m_nu` from 0.03 to 0.3 eV at 64 modes to 10/Mpc: 1.42e6 to 0.68e6
  steps, `solve_eb` 148 to 90 ms). `delta_c` and `delta_b` today keep
  their error against a tight solve below k = 1/Mpc (3.5e-4 either way)
  and move by at most 2.1e-3 at k = 10/Mpc, median 6e-6. The bins'
  monopoles are then good to about 2e-3 of their peak, so a launch that
  reads them names `psi_i_0` with a weight. DISCO-CMB's polarization
  weights name `psi_q_0..2`, and its massive-neutrino TT and EE moved by
  2e-5 (73 to 66 ms).
- Write `1.0 / a` and `inv_k = 1.0 / k` exactly so: LLVM merges equal
  divisions only. `1 / k^2` is `inv_k * inv_k`, never `1.0 / (k * k)`
  (2026-12-13): a second-order sweep of that quotient divides by `k^8`,
  below float32 for `k < 1.8e-5 / Mpc`.
- The kernels run in single precision. Many expressions are rescaled so that
  their values and the second derivatives the sensitivities take stay in
  float32's range (comments marked `single precision:`). Keep them as
  written.

### components/recombination.py and recfast.py: the background block

- `Recombination` is the interface a recombination code fills. It holds
  the conformal time `tau` (rate one, from the radiation era's closed form)
  and the optical depth `kappa`, provides `opacity`, `cs2`, `xe` and the
  quantities a code's rates read (`zred`, `Hz`, `n_H`), and its `z_re`
  parameter centres CAMB's tanh reionization (0: none). A subclass provides
  `xe_rec`, `Tmat` and `dTm_dz` from states of its own.
- `RECFAST` (`recfast.py`) is the one code, with `thermo = (x_H, x_He,
  T_m)`. The built-in models list it as their last
  component, and `swap` replaces it like any other.
  `ReionizationDepth` adds the state `kappa_reio`, whose value today is
  `tau_reio`. A launch weights it by `REIO_ERROR_WEIGHT` = 1e4, so that the
  steps resolve the derivative in `z_re`. The state and its weight make a
  solve slower, so a model adds it only when it needs `tau_reio` or that
  derivative (`LCDM.add(ReionizationDepth, name=...)`).
- The rates take powers through shared logarithms (`exp(b * log(x))`, `x
  sqrt(x)` for `x^1.5`): libdevice's `powf` dominated the block's step.
- Hydrogen leaves Saha equilibrium by redshift (`Z_H_SAHA_END`, blended over
  `DZ_H_SAHA_BLEND`): RECFAST's switch on `x_H` is a jump in the Jacobian,
  which Rosenbrock steps overshot. Helium's switch tests the Saha fraction
  at `z`, since a test on the state could switch back and creep. `1 - x_He`
  has a floor of 1e-6.
- numba-cuda-mlir and Enzyme constrain the helpers: a helper returns from
  one place, and a helper inlined at two call sites or a local assigned in
  several branches gives a memref phi LLVM rejects. The docstrings say
  where.
- The RECFAST constants live in `recfast.py`, which carries RECFAST's UBC
  license, not MIT. `recombination.py` is MIT.

### models/: models and cosmologies

- A model is a class whose bases are its components in state order, a model
  among them standing for its own: `class LCDM(Model, Background, ...,
  ThomsonScattering, RECFAST)`, `class LCDM_MNU(LCDM, MassiveNeutrinos,
  name="LCDM+mnu")`. The recombination code is an ordinary component, and
  its `z_re` reaches the model through it. `Model.build` leaves it out
  unless `recombination=True`, since it integrates `tau` as a state. Class keywords are settings (`class Coarse(LCDM, LMAX_G=10)`).
  `add`, `swap`, `remove` and `with_settings` derive models at run time.
- A cosmology is an instance: immutable (`replace`), a JAX pytree of its
  parameters, `to_dict()`. The constructor raises for an unknown or missing
  key and runs `validate`: a key another component declares must keep its
  default (`validate_keys`), then each component's `check` classmethod runs
  (`DarkEnergy` rejects a `w` that reaches -1), traced values skipped.
  `from_dict` accepts a dictionary written for another model.
  `from_density_parameters(Omega_m=, Omega_b=, H_0=, ...)` converts and
  closes the budget with `omega_de` in one secant step on the model's own
  `aH(a = 1)`. A model whose expansion rate reads a state (a scalar field)
  gets its `H_0` from a solve instead.
- `resolved()` returns one class per (name, components, settings) with every
  setting explicit. The solver caches its kernels on it, so rebinding a
  setting compiles a new kernel and equal models share one.
- `build(...)` returns the model's `Equations`, and `state_names()` its
  perturbation state's element names.

### solver/_kernel.py: the joint kernel and the launch

- `joint_model(model, extra)` keeps the model's recombination component
  (`ValueError` without one), appends the component
  classes `extra` (DISCO-CMB's `LineOfSightSources`) and builds with time
  `a` and clock `a_prime = a aH`: the components write rates in conformal
  time, the driver divides them by `a'`, and every cosmology runs from
  `A_START` = 2e-7 to 1, today. The background states go last in the joint
  state.
- `parameter_layout(model, extra)` is the row: `k` in column 0, then the
  frontier, parameters in component and declaration order and hoisted
  quantities in provider order. A parameter only hoisted quantities or an
  observable read (`N_eff`, `omega_k`, `A_s`) stays on the host.
  `density_parameters` evaluates the hoisted quantities.
- `joint_kernel(model, extra)` returns the joint model and its
  `SplitKernels`: the background's right-hand side and pattern, its save
  hook `outputs` (what the perturbations read, `u`: the published
  quantities, then the background states not among them), each background
  state's place in `u`, and the perturbations' right-hand side `(y, a, p,
  u)` and pattern. `_prepare_solve` validates the cosmologies and `_pack`
  builds the rows and the initial state in JAX (one `jit` per model, wave
  number grid and batch size). The wave numbers must be concrete.
- `_launch` runs one modax solve of two Rodas5P `Block`s. The perturbations
  fuse their stages (`fuse_stages`, `FUSE_STAGES`): with every index of a
  stage literal the stage vectors live in registers and ptxas spills, 20 to
  35 percent faster at large batches. The background
  steps its stages in a loop (`Rodas5P(stage_loop=True)`): unrolled, its
  3500-instruction recombination rates stalled the step on instruction
  fetches while the wave modes waited for its nodes. It
  integrates once per cosmology and publishes `u` at each of its steps and
  at `NODE_TIMES` scale factors inside them (modax's `node_times`), at most
  `BACKGROUND_NODES` nodes, with slopes. It saves at the two ends alone
  (`save_ends`) unless the caller asks for its history (the tests' joint
  history). The perturbations of
  every (wave mode, cosmology) pair read its cubic Hermite interpolant. Rows
  go `k_idx * n_cosmo + cosmology_idx`, and the highest wave modes launch
  first. `_error_weights` builds the error weights: named states or arrays,
  then `thermo_weight` for the background and `REIO_ERROR_WEIGHT` for
  `kappa_reio`. `_launch` returns the two blocks' outputs.
- Save hooks: `build_keep_hook(model, names, layout)` (cached by
  `_keep_hook`) is a device function `(y, a, p)` of the joint state returning
  the named state elements and quantities, and `_split_hook` adapts it to the
  perturbation block's `(y, a, p, u)`. modax compiles one kernel per model,
  settings, kept names and sensitivity columns, tens of
  seconds plain and minutes with columns, and keeps it on disk
  (`cache=True`).
- Derivatives: modax integrates a sensitivity column per tangent direction
  in both blocks, and the published nodes carry the background's
  derivatives. A thread holds at most `MAX_SENSITIVITY_STATE` = 330
  components (five columns of LCDM's 55 joint states), and more
  directions run in groups of that width, each in a thread of its own beside
  a copy of its trajectory. `split_derivatives=True` gives every direction
  such a thread: less work per thread and memory that does not grow with the
  parameters, at the price of repeating the primal.
- Precision: the kernels run in single precision, and `modax()` sets
  modax to it before the first solve. The host stays in double.

### solver/_solver.py: `solve_eb`

- `solve_eb(cosmologies, k, a, *, extra, keep, rtol, atol,
  first_step, max_steps, error_weights, thermo_weight, split_derivatives)`
  takes one cosmology or a sequence of one model's and returns
  `(n_cosmologies, len(keep), n_k, n_a)`, names in `keep` order and the rest
  in the caller's order, so the device never holds the history. `a` is
  strictly increasing from `A_START`. Keep `tau` for the conformal time (its
  value at `a = 1` is the conformal age).
- `keep` takes names and sequences of names, flattened in order
  (2026-11-29). `cosmology.replace(omega_g=...)` sets a derived column of
  the parameter row (`derived_parameters` returns them, computed or set,
  and `cosmology.omega_g` reads one: `Model.__getattribute__` answers the
  derived names before the provider methods the class inherits)
  in place of the computed one, a pytree leaf that derivatives reach; it
  stays when a parameter it is computed from changes, and in a mixed batch
  the others keep their computed value. It replaced `solve_eb(inputs=)`
  and `solve_inputs` (2026-11-29). The initial state stays the
  cosmologies'.
- Derivatives hold the scale factor fixed. `jax.jvp` costs one column,
  `jax.jacfwd` one per parameter, and over a batch take
  `jax.vmap(jax.jacfwd(f))` of one cosmology's function. Reverse mode
  goes through `modax.by_forward_mode(kept, independent_rows=True)` in
  `solve_eb`: a forward column per moving parameter column, seeded in
  every cosmology at once, which JAX transposes. modax's own reverse mode
  would seed a unit column per initial state and row column, about 100 for
  LCDM, which cancel at low `k`: the NUTS gradient of 2 massive-neutrino
  cosmologies took 6.4 s that way and 0.68 s this way (8 cosmologies ran
  out of memory before, 0.92 s now). `jit` must sit outside it.
- Second derivatives (2026-12-13, needs the modax and numba-enzyme
  releases with second-order sensitivities): `jax.hessian` and
  `jax.jacfwd(jax.jacfwd(f))` of a solve integrate a column per pair of
  directions in both blocks; reverse mode outermost raises. They are
  exact: the implicit steps take the equations' third derivatives by a
  third forward sweep, with no finite difference and no term left out
  (the user's decision; both shortcuts were tried and removed). In
  float32 that sweep was NaN throughout for two reasons in Enzyme's
  quotient rule, which numba-enzyme now avoids at the third level by
  spelling `a / b` as `a * pow(b, -1)` and `a / C` as `a * (1 / C)`:
  `1 / a` at 2e-7 divided by `a^8`, and the Doppler width's constant
  6e-10 by its eighth power, a literal zero. One expression of RECFAST
  then still overflowed, `(CR T)^1.5` as a root of `CR T` (1e17), now
  `CR_15` times `T^1.5`. A divisor or a root's argument whose fourth
  power leaves float32 fails at third order as it did at second. `R` in
  `omega_b`, `omega_c` at 8 modes and rtol = atol = 1e-6 is 5e-5 of its
  largest entry from a float64 build's Hessian (median 6e-7), symmetric
  to 3e-7, where central differences of `jax.jacfwd` are 0.6 percent
  off. The second-order kernel compiles in about 175 s, then loads from
  the disk cache; a call takes 0.8 s. `test_solve_eb_second_derivatives`.
  To find an expression that leaves float32, run the three sweeps on
  every local of a provider at states of a trajectory along its real
  columns: zero directions alone hide the overflow of a product of
  tangents.

### observables/power_spectrum.py

`matter_power_spectrum(k, *, delta_c, delta_b, omega_c, omega_b, A_s, n_s,
k_p)` is one cosmology's linear CDM and baryon `P(k)` from the contrasts
`solve_eb` keeps (`thermo_weight=0.1` suffices for it). A batch is a
`jax.vmap` over the keyword arguments with `in_axes=(None,)`.

### components/_util.py

The massive neutrinos' momentum bins: CAMB's for `NQMAX` 3 to 5 and a
generalised Gauss-Laguerre rule above, cached per `NQMAX`.

## Testing

- One test file per source folder (`test_components.py`, `test_models.py`,
  `test_solver.py`, `test_observables.py`) and `test_init.py` for the
  interface, each with a section per module under a banner comment.
  `test_components.py` defines toy components named like the package's, so
  its later sections reach the real ones as `gravity.Background`,
  `species.Photons`. Shared code lives in `tests/helpers.py` (host stand-ins,
  `MODELS`, components added from outside: `SecondDarkMatter`,
  `Quintessence`, `CosmicTime`, named fluids, `_solve_batch` for the joint
  history) and `tests/sweep.py`, imported by name (`pythonpath`).
- A test that launches a kernel carries `@pytest.mark.gpu`. A run with `-m
  "not gpu"` keeps JAX on the CPU and may run beside a GPU run. With `-n`
  and the GPU tests included, pass `--dist loadgroup`, which keeps every GPU
  test on one worker: two processes on one GPU return garbage. It is not in
  `addopts`, since pytest-benchmark takes any `--dist` for an xdist run and
  disables the benchmarks.
- A GPU run's time is its kernels. The GPU tests share two keep sets from
  `helpers.py`, each at its own save times: `PK_KEEP` today alone, which
  every derivative test keeps, and `DIAG_KEEP` on `DIAG_A`. The fast suite's
  derivative tests take the `two_columns` fixture, which caps a thread at two
  columns. Tests marked `slow` (deselected by `addopts`) need kernels the
  fast suite does not build. The fast suite has 136 tests, 15 on the GPU,
  and `-m ""` runs all 152, 31 on the GPU.
- `test_the_suite_stays_within_its_kernel_budget` fails when a run built
  more kernels than `KERNEL_BUDGET`. `helpers.count_kernels` counts the
  cache misses of modax's private builders `make_graph_kernel` and
  `make_generated_kernel`, and the test skips without them.
- Accuracy tests compare against CLASS (classy, dev group), computed on the
  fly. `tests/sweep.py` sweeps a fixed-seed Latin
  hypercube of 32 cosmologies per model against CLASS and a self-convergence
  reference. `test_recfast_matches_class` allows `MAX_STRADDLED` cosmologies
  whose step straddles the matter temperature's switch. Their `c_b^2`
  rings at up to 1.4 percent below the switch window, down to
  `STRADDLED_REACH`, where the test gates them at `CS2_STRADDLED_GATE`.
- Noise-limited gates flip under a change to any kernel's bits. Rerun with a
  nudged `H_0` before bisecting one of them.

## Examples

`examples/<name>.ipynb` is one minimal case of one use each, committed with
its outputs. The docs show them through MyST-NB without executing them (they
need a GPU), and `docs/examples` is a symlink to `examples/`. A new notebook
goes in the "Examples" toctree of `docs/index.md`. After changing one, rerun
it with `uv run jupyter execute --inplace examples/<name>.ipynb` and commit
the outputs. ruff lints and formats the notebooks too.

- `batched_power_spectra`: start here, `P(k)` of a batch, timed
- `power_spectrum_derivative`: the derivative of `P(k)` by `jacfwd`
- `power_spectrum_jacobian`: the Jacobian of `P(k, a)` in several parameters
- `comparison_with_class`: CDM and baryon spectra against CLASS
- `correlation_function_multipoles`: Kaiser `xi_0`, `xi_2`, `xi_4` and their
  derivatives
- `redshift_space_power_response`: `P(k, mu)` with Kaiser and
  Alcock-Paczynski, response maps
- `fisher_forecast`: a Euclid-like galaxy clustering forecast
- `setup_n_body_ics`: initial conditions for an N-body run

The notebooks build cosmologies with `from_density_parameters`, save at
their redshifts, and keep `tau` where they need a distance.

## Contributing

- Fork from `main`
- MIT license, and `recfast.py` also carries the RECFAST (UBC) license
- Update the documentation when changing APIs or settings
- Discuss major changes via issue or email first (see CONTRIBUTING.md)

## Important Notes

- **GPU or CPU:** the solve runs on a CUDA GPU or on the CPU through
  modax's CPU target, in single precision on both. The host-only tests need
  neither.
- **JAX 64-bit:** `import discoeb` enables `jax_enable_x64` and turns off
  JAX's GPU preallocation (`_jax_config.py`, imported first), since the
  kernel's local memory lies outside JAX's pool.
- **numba reads sources at kernel build time:** do not edit a tree's
  sources while a GPU run imports from it.
- **Units:** neutrino masses in eV, wave numbers in 1/Mpc, conformal time in
  Mpc, the scale factor dimensionless.
