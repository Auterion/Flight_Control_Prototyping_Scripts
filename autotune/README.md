# Installation

Poetry and uv both create the environment and install the dependencies.

## Using Poetry (recommended)
1. Get [poetry](https://python-poetry.org/docs/): `curl -sSL https://install.python-poetry.org | python3 -`
2. In this directory, run `poetry install`
3. Start the GUI: `poetry run python3 autotune.py`

## Using uv
1. Get [uv](https://docs.astral.sh/uv/): `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. In this directory, start the GUI: `uv run autotune.py`. The first run installs the dependencies.

## Upgrading
At startup, the tool checks for a new version on the branch of your checkout and shows a banner at the top of the window. *Upgrade* pulls it (fast-forward only, local changes are kept), installs the new dependencies if they changed, and *Restart* starts the new version with the current session restored. To upgrade manually: `git pull`, then `poetry install` (uv installs them on the next `uv run`).

![Upgrade banner](docs/gui_update_banner.png)

![Autotune GUI main window](docs/gui_main_window.png)

![Autotune GUI robustness tab](docs/gui_robustness.png)

# Tuning Worflow

## Fixed-Wing Rate Tuning

**Prerequisites**:

- Requires valid airspeed measurement on vehicle
- Correctly set FW_AIRSPD_TRIM

### Flight Maneuvers

Ensure your vehicle passes the pre-tuning test as outlined [here](https://docs.px4.io/main/en/config/autotune_fw.html#pre-tuning-test).

#### Use automated maneuvers (Recommended)

1. Configure your setup to use the PX4 autotune maneuvers without applying the identified gains online:

```
   FW_AT_APPLY = Do not apply the new gains (logging only) 
   FW_AT_AXES = 7  # Enables maneuvers on all three axes (adjust as needed) 
   FW_AT_SYSID_F1 = 10
   FW_AT_SYSID_TYPE = Logarithmic sine sweep
```

2. Enable an [autotune switch](https://docs.px4.io/main/en/config/autotune_fw.html#enable-disable-autotune-switch) on your RC transmitter. 
3. Follow the procedure described [here](https://docs.px4.io/main/en/config/autotune_fw.html#auto-tuning-procedure) to perform the maneuvers.
Since FW_AT_APPLY is set to logging only, step 5 of the procedure (applying new gains and testing) will not be executed.

#### Perform manual maneuvers

Perform these maneuvers separately for each axis: roll, pitch, and yaw.

1. Fly in stabilized mode and start from level flight.
2. Apply a manual sine chirp input (sine wave with increasing frequency) on the selected axis. Avoid any other control inputs simultaneously.
3. For pitch and yaw: The amplitude of the input should not be too high, but should be enough to overcome noise.
4. Repeat the maneuver a few times if necessary to capture good data.

### Using the Tool

#### Load the flight log and select the relevant tuning loop (roll, pitch, or yaw):

![Data selection window](docs/gui_data_selection.png)

#### Window selection:

1. Select the portion of the log where the maneuver occurred with a left drag: the estimation range, which the model is fitted to.
2. Ensure the window starts from level flight and covers the full maneuver.
3. (Optional) Select another maneuver with a right drag: the validation range. The model is then judged on data it was not fitted to (fits, residuals and *Find parameters*): a model that fits the noise of the estimation range does not fit other data. Without a validation range, the model is judged on the estimation range.
4. The ✕ in the corner of a range removes it.
5. (Experimental) Use the coherence plot to check whether your input-output data have a strong enough linear relationship at the desired frequencies. It shows the coherence of each range in its color. For fixed-wings: \
   i. We are interested in frequencies between 0.5-10Hz. \
   ii. Values > 0.6 are sufficient. \
   iii. If the coherence function is oscillating dramatically, the identified model may be unreliable at those frequencies.
6. Once you have identified the window, load the selection into the tool.

<table>
  <tr>
    <td align="center">
      <b>Good window selection</b><br>
      <img src="https://github.com/user-attachments/assets/25c30295-6825-4cb4-828e-47eaa17e1557" width="400"/><br>
      <i>Starts from level flight and covers the full maneuver. Coherence is sufficient.</i>
    </td>
    <td align="center">
      <b>Bad window selection</b><br>
      <img src="https://github.com/user-attachments/assets/1e05d411-37cf-42ab-8d6f-0cbbbb00921c" width="400"/><br>
      <i>Does not isolate the maneuver. Coherence is insufficient. </i>
    </td>
  </tr>
</table>

#### Model Verification

1. Check that the estimated dynamic model correctly tracks the actual aircraft output.
   The model curve is the simulation of the model from the logged input; it can drift away
   from the output for a model with an integrator, such as a rate loop. The prediction fit
   compares instead the output predicted one *prediction horizon* ahead from the logged data:
   about the time scale of the loop (the default 0.1 s suits a rate loop, a slower loop needs
   a longer horizon). A longer horizon turns the prediction into the drifting simulation.
   With a preset that has the flown gains, the closed-loop fit replays the logged reference
   through the model and these gains.
   With a validation range, the fits, the model curve and the residuals are those of the
   validation range. The Bode shows the plant measured on both ranges: a model can only fit
   both if they agree, otherwise the plant differs between the maneuvers or one of them is
   poorly excited.
   *Find parameters* picks the orders of least predicted squared error: the mean squared
   error of the prediction plus, for each parameter of the model, the output variance divided
   by the number of samples (Morelli's criterion). A higher order must improve the prediction
   by more than this share of the output variance, otherwise it only fits the noise.
   With a validation range, it picks instead the orders of least mean squared error of the
   prediction of the validation range (cross-validation): a parameter that only fits the
   noise of the estimation range does not predict the validation range, so it needs no
   penalty.
2. If not, adjust the system order (number of poles and zeros) and/or delay parameters.
3. Verify that the system is minimum-phase (i.e., zeroes lie inside the unit circle).

<img src="https://github.com/user-attachments/assets/87168b77-1b52-4d6f-bb4d-ace3f76fe4ee" width="700"/>

#### Model Check

A controller tuned on a wrong model can be unstable on the vehicle. *Model check* gives a
verdict on the model, for the gains currently set:

- **✓ Good**: every check passes.
- **⚠ Caution**: a check is borderline or could not be made (–): the model is not known to
  be good.
- **✕ Bad**: the data contradict the model.

The checks compare the model with the plant measured from the data (the points of the Bode
plot, estimated without a model structure) where the stability of the loop is at stake: the
band from 1/3 to 3 times its crossover. The Bode plot always shades this band, with or
without data to check the model on. The verdict therefore follows the gains: a model can be
good for the flown gains and not for a faster tuning, whose band leaves the frequencies the
maneuver excited.

| Check | Passes when |
|-------|-------------|
| Excitation | The plant is measured reliably (coherence ≥ 0.6, the black points of the Bode plot) on both sides of the crossover, and at 70% or more of the frequencies of the band |
| Prediction fit | It is at least 70% (fails below 60%) |
| Model vs measured plant | Over the band, the model is within 1 dB and 8° of the measured plant (median; fails beyond 3 dB or 15°) |
| Margins on the measured plant | The gains have at most 10° less phase margin and 30% less modulus margin on the measured plant than on the model (fails beyond 20° or 50%) |
| Flown gains on the model | The model is stable with the gains flown in the log, when the preset gives them |

A loop can be safe at its crossover: it has none, or more than 90° of phase margin there,
as a low feedback gain next to a feedforward (e.g. a fixed-wing rate loop). It is then
checked where its gain comes the closest to −1 instead. When its gain stays far from −1 at
all frequencies (modulus margin of 0.75 or more), no band has to be excited, and the model
is compared over all the measured frequencies. The Bode plot then still shades the band
around its crossover, or around its closest approach to −1 when its gain stays below 1.

Click the verdict for the details of each check: what it found, what it takes to pass and,
when it does not pass, what to do. *Show this band on the Bode plot* zooms the Bode plot on
the band, where the model can be compared with the measured points (a double click on the
plot restores its range). This window can stay open: it follows the gains.

<img src="docs/gui_checks_details.png" width="600"/>

While the model is not good, a banner over the gains gives the reason. On *Bad*, the
gains are also struck through until *Use anyway*, which holds until the next model.

![Bad model](docs/gui_model_check.png)

Without a *reference* in the preset, the plant is measured from the input, which the feedback
biases where it dominates the excitation. When the residuals show this feedback (Residuals
tab, lags ≤ 0), the excitation cannot be checked and the verdict is a caution at best.

#### Tuning Check

The model check tells whether the model can be trusted; *Tuning check*, over the gains,
tells whether the gains currently set leave enough stability margin on that model:

- **✓ Good**: the loop is stable and every margin reaches its minimum.
- **⚠ Low margins**: a margin is below its minimum.
- **✕ Unstable**: the loop closed on the model is unstable.

| Margin | Minimum |
|--------|---------|
| Gain margin | 6 dB |
| Phase margin | 45° |
| Modulus margin (distance of the loop gain to −1) | 0.5, a sensitivity peak of 6 dB |
| Delay margin | 1 sample of the model, whose delay may be underestimated by one |

Click the verdict for the details of each margin, in the same window as those of the model
check. While the tuning is not good, the banner over the gains gives the reason, next to
that of the model check. The margins are those of the model: they hold as far as the model
check is good.

Both checks are automated and based on good-practice rules: they do not guarantee a stable
or good behavior on the actual vehicle, as the top of the details window reminds.

![Tuning with low margins](docs/gui_tuning_check.png)

#### Tuning Gains

The PID tab starts from the gains flown in the log, when the preset gives them. Once you
tune them, selecting other data asks whether to replace your tuning with the gains flown in
that log (when it gives them), otherwise your gains are kept to try them on it. The reload
button at the top left of the PID tab restores the flown gains and PID options: it is enabled
while they differ from yours.

1. Set all gains to zero
2. Increase the P-gain until the step response shows oscillations. Then reduce the P-gain by approximately 50%:

   <b>Increase P-gain</b><br>
   <img src="https://github.com/user-attachments/assets/db05a018-f9fb-4b3c-9f55-a4d7a577251f"/>

   <b>Decrease by 50%</b><br>
   <img src="https://github.com/user-attachments/assets/77dc38aa-f829-4878-a58e-32d775fa542c"/>

3. Adjust the I-gain to achieve a good step response with acceptable steady-state error.

   ![image](https://github.com/user-attachments/assets/78f3bca5-2642-44e2-b3f2-7444fc4ffa40)

4. Fine-tune both gains as needed. At the 1 second mark, a disturbance is injected into the system. The tuned response to this disturbance is visible in the step response plot.

5. Use the Bode plot to confirm that the resonant frequency peak remains below 0dB.

   ![image](https://github.com/user-attachments/assets/86d99295-43a8-47a9-b052-324ab5ac3082)

### Sessions

*Save session…* writes the state of the tool to a YAML file, and *Load session…* restores
it. Both let you choose the groups to save or load:

![Session groups](docs/gui_session_dialog.png)

| Group | Content |
|-------|---------|
| Data | Log (path relative to the session, absolute path and SHA-256), preset, input and output signals, estimation and validation ranges |
| Pre-processing | Offset removal, HP and LP cutoffs, input scaling, trim airspeed |
| Model structure | Poles, zeros, delays, method, prediction horizon |
| Model result | Coefficients, delay and sample time of the model, as identified or edited |
| Tuning | PID or GMVC tab, gain form, gains, PID options, GMVC sliders |
| Others | Step info limits, step simulation, model output offset |

Loading the whole session reproduces the saved state: the model is restored, not identified
again. Loading only some groups carries them over to the current state, e.g. the tuning of a
session onto the model of another log. Then:
- The gains are kept as saved, even with the GMVC tab active, until a GMVC slider moves.
- Model result also sets the poles, zeros and delays.
- Data without Model result runs the identification, as *Select data* does.
- A model loaded without its data, pre-processing and structure enables *Run identification*:
  it may not be the model these settings identify.
- A model loads without data too: the plots of the closed loop are shown, the fits are not.

The log is looked for next to the session first, so a folder holding both can be moved or
shared. A log that differs from the saved one is only loaded once confirmed.

### Parameters of the Log

*Log → Parameters…*, in the main window and in the data selection window, lists the
parameters of the loaded log:

![Log menu](docs/gui_parameters_menu.png)

They are in a group per application that can be collapsed: the PX4 parameters, then the
settings of each AuterionOS app. A parameter changed in flight tells its values and when it
changed, and the unit and the description are shown when the log holds them (the full
description is in the tooltip).

![Parameters by application](docs/gui_parameters.png)

The search keeps the parameters matching every word typed. A word matches a name when its
characters are found in order, each one right after the previous one or at the start of a
word (`mcroll` finds `MC_ROLL_P` and `MC_ROLLRATE_P`, `rate` finds `MC_ROLLRATE_P`), or the
start of a word of the description (`airspeed trim`).

![Parameter search](docs/gui_parameters_search.png)

### Applying the Gains

1. The gains shown in the parallel form correspond to the PX4 rate controller parameters.
   ![image](https://github.com/user-attachments/assets/2db77238-bd33-4454-af1f-a38901571e88)

   For parameters in other units, set the preset's gain scale (e.g. 0.001 for `ICE_IDLE_RPM_P` and `ICE_IDLE_RPM_I`, defined per 1000 rpm): the PID tab then shows and edits the gains in parameter units.

2. If the identified parameters are strongly different to the currently set ones (more than 30% for multiple axes), an incremental application while flying is recommended (not prior to takeoff, during takeoff, or during landing).

3. For all loops tuned with the strategy outlined in this guide: increase the respective integrator limit parameters to 1 (FW_RR_IMAX, FW_PR_IMAX, FW_YR_IMAX).
