# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the `autotune` module within the Flight Control Prototyping Scripts — a PyQt5 GUI application for PX4 fixed-wing/multirotor rate controller tuning via system identification from flight logs.

## Setup and Running

**Install with Poetry (recommended):**
```bash
cd /home/mathieu/src/Flight_Control_Prototyping_Scripts/autotune
poetry install
poetry run python3 autotune.py
```

**Or with uv** (reads the same `pyproject.toml`; it shares `.venv` with Poetry and
re-syncs it to its own `uv.lock`, so run `poetry install` again before using Poetry):
```bash
uv run autotune.py
```

**Run simulation-based test (no GUI data needed):**
```bash
poetry run python3 simulated_autotune.py
```

**Run the unit/functional tests:**
```bash
# pytest is in the dev group; the GUI tests need Qt's offscreen platform
QT_QPA_PLATFORM=offscreen poetry run pytest -v
```
`test_presets.py` covers preset load/save (seed, round-trip, order, corrupt-file
fallback); `test_preset_dialogs.py` drives `PresetEditDialog` headlessly to verify
the add/edit/rename/create/delete behavior; `test_system_identification.py` checks
the ARX fit is not biased by an operating point offset, that this offset removal
can be turned off, the k-step-ahead ARX prediction, and the frequency response
measured from the data (not biased by the feedback when measured from the reference), and
the residual tests (white residuals of the true model, missed dynamics at positive lags,
feedback at lag 0 and negative lags); `test_loop_model.py` checks the
closed-loop model (loop gain, closed-loop poles, sensitivities);
`test_pid_design.py` checks the GMVC design (the closed form for one delay, any delay,
any number of poles and zeros) and the feedforward putting P on the measurement; `test_fit_metrics.py`
checks the gain-form conversion, the loading of the flown controller from a preset
(its gains times their mean gain compression over each range, told with the flown gains; its pre-loading in the main window, a tuning kept when
loading other data unless the flown gains are confirmed, the reload button and its state), the closed-loop replay fit, the prediction
fit (not spoiled by the drift of an integrator) and the predicted squared error the
parameter search ranks by (penalizing the parameters that do not improve the prediction),
and the validation range (its own reference and gains, the model judged and the parameter
search ranking on it);
`test_model_check.py` checks the model check (the verdict on simulated loops: a wrong gain,
a missed delay that only matters for a fast loop, a missed resonance, a crossover outside the
excited band, a range too short for the band, a loop checked where it is the closest to −1,
a loop far from −1, closed-loop data without a reference, the prediction fit as a floor; on
the x500 log: the swept range good, the weakly excited one bad; the badge, the
banner, the struck gains and their "Use anyway", the details, the band of interest shaded on
the Bode plot for any loop, with or without data, and the link zooming on it);
`test_tuning_check.py` checks the tuning check (good with enough margins, a caution for each
margin below its limit, unstable; its badge over the gains following them, the banner
putting the worst warning first, the details opened at the tuning check under their
disclaimer, the link to the robustness plots, a badge as wide whatever its verdict);
`test_session.py` checks the sessions (every group reproduced exactly after a save and
load, a model loaded without data, a tuning kept on another model, the identification run
or flagged depending on the groups loaded, the log found next to the moved session or
confirmed when it differs, the version and format checks, the group dialog, the session
restored after an upgrade restart);
`test_pid_gains.py` drives the PID tab's Ideal/Standard ↔ Parallel form selection and
its parameter units (preset gain scale), the GMVC feedforward cancelling P on the error,
and that Enter in a field does not press the "Select data" button;
`test_log_parameters.py` checks the parameters read from a log (PX4 ones with the unit,
description and value labels of the log, those changed in flight, the settings of each
AuterionOS app, a log without metadata or settings) and their search (fuzzy match on the
name, words of the description); `test_parameters_window.py` checks the parameters window
(a collapsed group per app, the search hiding the other parameters and groups, the groups
expanded while searching and restored after, the Log menu of the main window and of the
data selection window enabled by a log, the open window following the log, the one of the
modal data selection not blocked by it);
`test_updater.py` checks the upgrade reminder on throwaway git repositories (only
the new commits of the tool, none when the checkout cannot be fast-forwarded, the
fast-forward, the dependency sync, local changes kept) and its banner;
`test_plots.py`, `test_data_selection.py` and `test_pid_analysis.py` check the data
shown by the pyqtgraph plots (curves, margins, legends, kept zoom, linked axes, estimation
and validation range selection and removal, restoring a saved selection, ranges forgotten when another log is opened or when out of the data, coherence of both ranges, plant model against its measured frequency response, residual correlations, robustness plots updated once their tab is shown, the step response measured with the flown gains: from the reference of the preset, whatever the units of the signals, not biased by the quiet parts of the log, its metrics, next to the model's with the tuned and with the flown gains on the step response plot). `conftest.py` closes the windows a test leaves open: an open window
repainted while its pyqtgraph scene is garbage collected segfaults. These run in CI via
`.github/workflows/autotune_tests.yml`.

## Code Quality

The root repo uses pre-commit hooks with **black** (formatting) and **isort** (imports, Black profile). Run manually:
```bash
cd /home/mathieu/src/Flight_Control_Prototyping_Scripts
poetry run black autotune/
poetry run isort --profile black autotune/
```

## Architecture

### Data flow
```
ULog Flight Log → data_extractor.py → data_selection_window.py →
system_identification.py (ARX/RLS) → pid_design.py (GMVC) →
autotune.py (Bode/step response validation, model_check.py and tuning_check.py
verdicts) → PX4 gains
```

### Module responsibilities

- **`autotune.py`** — Main PyQt5 GUI window (~900 lines). Orchestrates the full workflow: log loading, axis/vehicle-type selection, model parameter configuration, gain computation, and result visualization in three pyqtgraph tabs (General: logged data, poles/zeros, step response of the model with the tuned gains, with the flown gains and the one measured with the flown gains, Bode; Robustness: Nyquist with margins, sensitivities, root locus; Residuals: residual autocorrelation and residual-input cross-correlation), and the checks: the verdict of the model check next to the fits, the band of interest of the loop on the Bode plot, the verdict of the tuning check and the banner of both over the gains.

- **`data_extractor.py`** — Parses PX4 ULog binary logs using `pyulog`. Extracts and interpolates signals (rates, setpoints, actuator outputs, airspeed). Returns numpy arrays aligned to a common time base.

- **`log_parameters.py`** — `readParameterGroups`: the parameters of a log by application (PX4, then each AuterionOS app from the `aos_settings` info message), with the unit, description and value labels of the metadata the log holds and the changes in flight, and `matchesQuery`, the search over them (`fuzzyMatch` on the name: characters in order, each one after the previous one or starting a word). No Qt.

- **`parameters_window.py`** — `ParametersWindow`: non-modal window listing the parameters of the loaded log in a collapsible group per application, with the search, and the *Log → Parameters…* menu bar opening it (`logMenuBar`). The main window and the data selection window each have their own, as their child: the modal data selection blocks the one of the main window.

- **`plot_style.py`** — Shared pyqtgraph helpers: light dataviz palette, plots whose double-click restores a default range (kept across data updates), corner text overlays, shaded bands, info tooltips over plot titles, hover readout, and X-range linking across tabs.

- **`data_selection_window.py`** — Interactive pyqtgraph window (left drag selects the estimation range, right drag the optional validation range, ✕ removes a range) for selecting the maneuver time window and inspecting signal quality/coherence before running identification. Loads input/output presets via `presets.py` and lets the user add/edit/delete them through `preset_dialogs.py`.

- **`session.py`** — Saves/loads a session: the state of the interface in a YAML file, by group (data, pre-processing, model structure, model result, tuning, others), with the group dialog. The log is referenced by its path relative to the session, its absolute path and its SHA-256. `Window.sessionState()` / `Window.applySession()` in `autotune.py` capture and restore the groups, and `DataSelectionWindow` restores a saved selection (`currentSelection()`).

- **`updater.py`** — Upgrade reminder: at startup, a background `git fetch` looks for new commits changing the tool on the branch the checkout tracks, and `UpdateBanner` (top of the main window) offers to fast-forward the checkout, sync the dependencies if they changed (`poetry install`, or `uv run` on restart) and restart; `Window.restartWithSession()` saves every group of the session to a temporary file that the new version restores (`--restore-session`) and deletes. Silent when offline, outside a git checkout, or on a branch with local commits.

- **`presets.py`** — Loads/saves input/output presets from the user-editable `presets.yaml` (next to the code). Seeds the file with `DEFAULT_PRESETS` on first run; falls back to defaults if the file is missing or unparseable. A preset can also describe the flown controller (reference signal, gain parameter names, ideal/parallel form, gain scale, logged gain compression that multiplied the gains in flight, PID options), which pre-loads the PID and drives the closed-loop replay fit.

- **`preset_dialogs.py`** — `PresetEditDialog`: a Qt dialog to add, edit, or delete a preset, with an old→new signal diff that switches to "create" mode when the preset is renamed, and the controller reference, gain parameters, gain scale, gain compression, form and PID options.

- **`system_identification.py`** — Preprocesses signals (bias removal, filtering) and runs weighted RLS to fit an ARX model. Returns numerator/denominator polynomial coefficients.
  Also measures the frequency response from the data (Welch averages, from the logged
  reference in closed loop), which the Bode plot shows against the plant model, and the
  residual correlations of a model on the preprocessed data it was fitted to.

- **`arx_rls.py`** — Core recursive least-squares implementation. Assumes ARX model: `A(q⁻¹)y(k) = q⁻ᵈ B(q⁻¹)u(k) + A(q⁻¹)e(k)`. Uses matrix-inversion-free update for efficiency.

- **`pid_design.py`** — Computes PX4-compatible P/I/D gains from identified model polynomials using **General Minimum Variance Control (GMVC)**. Inputs: ARX coefficients, sample time, rise time, damping ratio.

- **`loop_model.py`** — `LoopModel`: the closed loop (identified plant + PX4 PID, delay inside the loop) as a two-degree-of-freedom controller `u = C_r r - C_y y`. Provides the time simulation, loop gain, closed-loop poles/stability, stability margins and gang-of-six sensitivities used by the plots in `autotune.py`.

- **`checks.py`** — What the model check and the tuning check share: a `Check` (state, what it found, what it takes to pass, what to do) and a `Verdict`, whose level (good / caution / bad) is that of its worst check. No Qt.

- **`model_check.py`** — `checkModel`: verdict on the model for the loop closed with the current gains (good / caution / bad), the worst of its checks: excitation of the band from 1/3 to 3 times the critical frequency, prediction fit, model against the measured plant over that band, phase and modulus margins on the measured plant against those on the model, stability of the model with the flown gains. The critical frequency is the gain crossover or, for a loop safe there (none, or over 90° of phase margin), where the loop gain is the closest to −1; a loop whose gain stays far from −1 has none and is compared over all the measured frequencies. `frequencyOfInterest` centers the band the Bode plot shades for any loop: the critical frequency or, without one, the crossover, else the closest approach to −1. `ModelEvidence` holds what does not depend on the gains. No Qt.

- **`tuning_check.py`** — `checkTuning`: verdict on the gains (good / low margins / unstable) from the stability of the loop closed on the model and its gain, phase, modulus and delay margins against their limits, those the plots color the margins by. No Qt.

- **`check_widgets.py`** — Widgets of both checks: `CheckBadge` (verdict of a check, clicked for the details: the model's next to the fits, the tuning's over the gains), `ChecksPanel` (non-modal details of each check in plain sentences, following the gains, with links to the plots, under a disclaimer that stays in view), `ChecksBanner` (reasons of the checks that are not good, the worst first, with "Use anyway" on a bad model) and `ChecksCorner` (banner and tuning badge, in the corner of the tuning tabs).

- **`pid_analyse_window.py`** — Secondary pyqtgraph window with the step response of the flown controller, estimated from the logged data (reference of the preset to output) by Wiener deconvolution over sliding 4 s windows: `compute_step_responses` gives the response of all the excited windows together, which the main window also shows, and the response of each of them.

- **`closed_loop_sim.py`** — Simulates closed-loop behavior with the identified model and designed gains to validate stability before applying to the aircraft.

- **`simulated_autotune.py`** — End-to-end test on a synthetic 2nd-order system (no flight log needed).

### Key dependencies

| Package | Purpose |
|---------|---------|
| `control` | Transfer functions, Bode plots, pole-zero, simulation |
| `pyulog` | PX4 ULog binary flight log parsing |
| `pyqt5` | GUI framework |
| `pyqtgraph` | Interactive plots of the GUI windows |
| `numpy` / `scipy` | Numerical computing, signal processing |
| `pyyaml` | Read/write the user-editable `presets.yaml` |

### Sample logs for testing
Located in `logs/`: `quadrotor_sitl_jmavsim.ulg`, `quadrotor_x500.ulg`, `vtol_standard.ulg`.
