#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
    Copyright (c) 2021-2024 PX4 Development Team
    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions
    are met:

    1. Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
    2. Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in
    the documentation and/or other materials provided with the
    distribution.
    3. Neither the name PX4 nor the names of its contributors may be
    used to endorse or promote products derived from this software
    without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
    "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
    LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
    FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
    COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
    INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
    BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
    OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
    AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
    LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
    ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
    POSSIBILITY OF SUCH DAMAGE.

File: autotune.py
Author: Mathieu Bresciani <mathieu@auterion.com>
License: BSD 3-Clause
Description:
    UI tool for parametric system identification and controller design
"""

import argparse
import html
import os
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, replace

import control as ctrl
import plot_style as ps
import pyqtgraph as pg
from check_widgets import (
    CheckBadge,
    ChecksCorner,
    ChecksPanel,
    kModel,
    kModelCheckHint,
    kTuning,
)
from checks import kBad
from data_extractor import *
from data_selection_window import DataSelectionWindow
from loop_model import LoopModel, idealGains, parallelGains, scaledGains
from model_check import (
    ModelEvidence,
    bandAround,
    checkModel,
    feedbackCorrelation,
    frequencyOfInterest,
    kGoodFit,
    kPoorFit,
    measurePlant,
)
from parameters_window import ParametersWindow
from pid_analyse_window import compute_step_responses
from pid_design import computePidGmvc
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPalette
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsEllipseItem,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)
from scipy.signal import detrend
from session import (
    SessionError,
    SessionGroupsDialog,
    isSameLog,
    kSessionFileFilter,
    kSessionGroups,
    loadSession,
    resolveLogPath,
    saveSession,
    withDefaults,
)
from system_identification import (
    SystemIdentification,
    arx_predict,
    arx_transfer_function,
    kMinCoherenceSamples,
    kMinGoodCoherence,
    measured_frequency_response,
    residual_correlations,
)
from tuning_check import MarginLimits, checkTuning
from updater import UpdateBanner, restart


def computeNRMSE(y, y_est):
    # Normalized Root Mean Square Error (NRMSE) expressed as a percentage.
    if len(y) == 0:
        return -np.inf
    norm_ref = np.linalg.norm(y - np.mean(y))
    if norm_ref < 1e-10:
        return -np.inf
    return 100.0 * (1.0 - np.linalg.norm(y - y_est) / norm_ref)


def predictedOutput(num, den, delay, u, y, horizon, remove_offset=True):
    """Output and its prediction horizon samples ahead, from the first sample
    predicted from measured outputs: none is left when the horizon spans the
    data."""
    if remove_offset:
        u, y = u - np.mean(u), y - np.mean(y)
    prediction = arx_predict(num, den, delay, u, y, horizon)
    start = horizon + max(len(den) - 1, delay + len(num) - 1)
    return y[start:], prediction[start:]


def compute_prediction_fit(num, den, delay, u, y, horizon, remove_offset=True):
    """Fit of the output predicted horizon samples ahead."""
    return computeNRMSE(*predictedOutput(num, den, delay, u, y, horizon, remove_offset))


def compute_predicted_squared_error(num, den, delay, u, y, horizon, remove_offset=True):
    """PSE of the prediction horizon samples ahead: its mean squared error
    plus sigma_max^2 * p / N for the p parameters of the model.

    Morelli's criterion for the model structure (Klein and Morelli, Aircraft
    System Identification, 2006): a parameter is only worth adding when it
    lowers the mean squared error by more than sigma_max^2 / N, sigma_max^2
    being an upper bound of the noise variance: the output variance.
    """
    y, prediction = predictedOutput(num, den, delay, u, y, horizon, remove_offset)
    n_parameters = len(den) - 1 + len(num)
    return np.mean((y - prediction) ** 2) + np.var(y) * n_parameters / len(y)


def compute_prediction_mse(num, den, delay, u, y, horizon, remove_offset=True):
    y, prediction = predictedOutput(num, den, delay, u, y, horizon, remove_offset)
    return np.mean((y - prediction) ** 2)


def predictionHorizonSamples(horizon_s, dt):
    return max(1, int(round(horizon_s / dt)))


def search_criterion(
    u,
    y,
    dt,
    n_poles,
    n_zeros,
    delay,
    f_hp,
    f_lp,
    method="RLS",
    remove_offset=True,
    horizon=1,
    validation=None,
):
    """PSE of the model identified with these orders, inf if it fails.

    With validation data (u, y), the mean squared prediction error on it
    instead: a parameter that only fits the noise of the estimation data does
    not predict other data, so it needs no penalty (cross-validation).
    """
    try:
        sys_id = SystemIdentification(n_poles, n_zeros, delay, dt)
        sys_id.f_hp = f_hp
        sys_id.f_lp = f_lp
        sys_id.remove_offset = remove_offset
        sys_id.fit(u, y, method=method)
        num, den = sys_id.getNum(), sys_id.getDen()
        if validation is None:
            criterion = compute_predicted_squared_error(
                num, den, delay, u, y, horizon, remove_offset
            )
        else:
            criterion = compute_prediction_mse(
                num, den, delay, *validation, horizon, remove_offset
            )
        return criterion if np.isfinite(criterion) else np.inf
    except Exception:
        return np.inf


# Seconds, about the time scale of a rate loop: long enough to rank the models
# by their dynamics, short enough for the drift of an integrator not to dominate
kDefaultPredictionHorizon = 0.1
kMaxModelOrder = 7
kMaxCoefficientRowsShown = 7
# As the residual analysis of Ljung's System Identification Toolbox
kResidualLags = 25
# Frequencies shown on each side of the band of the model check, as a ratio:
# the points next to it show where the excitation stops
kBandZoomMargin = 2.0
kPanelGap = 10

kGainFormLabels = {
    "ideal": "Ideal/Standard\nKp * [1 + Ki + Kd]",
    "parallel": "Parallel\nKp + Ki + Kd",
}
kGainFormat = {"ideal": "{:.3f}", "parallel": "{:.4f}"}
# Loaded when the log gives no flown gains: the lowest slider values (in
# parameter units), except FF left at 0 (no feedforward) rather than its -1
# slider end
kMinimumGains = {"P": 0.001, "I": 0.0, "D": 0.0, "FF": 0.0}
kReloadGainsHint = (
    "Reload the gains and PID options flown in the log. Needs a preset "
    "with <i>gains</i> whose parameters are in the log."
)

# (min, max, step) of each slider. Parallel Ki and Kd are the ideal ones
# scaled by Kp, typically below 1: finer steps keep them from rounding to 0
kGainSliderRanges = {
    "ideal": {
        "P": (0.001, 4.0, 0.001),
        "I": (0.0, 20.0, 0.1),
        "D": (0.0, 0.2, 0.001),
        "FF": (-1.0, 1.0, 0.001),
    },
    "parallel": {
        "P": (0.001, 4.0, 0.001),
        "I": (0.0, 20.0, 0.01),
        "D": (0.0, 0.05, 0.0001),
        "FF": (-1.0, 1.0, 0.001),
    },
}


def compute_closed_loop_fit(num, den, dt, delays, gains, t, r, y, **pid_options):
    """Fit of the logged output replayed from the logged reference in closed loop.

    pid_options are the LoopModel options of the controller. Returns None when
    the replayed loop is unstable.
    """
    loop = LoopModel(num, den, dt, delays, gains, **pid_options)
    if not loop.isStable():
        return None
    y_replay = loop.simulate(t, r, np.zeros_like(t))
    return computeNRMSE(detrend(y), detrend(y_replay))


@dataclass
class LoggedData:
    """Data of a log range. u is the input scaled to the trim airspeed;
    reference and flown_gains are None when the preset does not give them."""

    t: np.ndarray
    u: np.ndarray
    y: np.ndarray
    reference: np.ndarray | None = None
    flown_gains: dict | None = None
    input: np.ndarray | None = None
    true_airspeed: np.ndarray = ()

    def resampled(self, dt):
        t_new = np.arange(0, self.t[-1] + dt, dt)

        def resample(values):
            if values is None or len(values) == 0:
                return values
            return resample_interp(self.t, values, t_new)

        return replace(
            self,
            t=t_new,
            u=resample(self.u),
            y=resample(self.y),
            reference=resample(self.reference),
            input=resample(self.input),
            true_airspeed=resample(self.true_airspeed),
        )


def showFit(label, fit):
    label.setText(f"{fit:.1f}%")
    if fit >= kGoodFit:
        label.setStyleSheet("color: green")
    elif fit >= kPoorFit:
        label.setStyleSheet("color: orange")
    else:
        label.setStyleSheet("color: red")


class ParamSearchWorker(QThread):
    finished = pyqtSignal(dict, float)
    progress = pyqtSignal(int, int)

    def __init__(
        self,
        u,
        y,
        dt,
        f_hp,
        f_lp,
        method,
        remove_offset=True,
        horizon=1,
        validation=None,
    ):
        super().__init__()
        self._cancel = False
        self.validation = validation
        self.u = u
        self.y = y
        self.dt = dt
        self.f_hp = f_hp
        self.f_lp = f_lp
        self.method = method
        self.remove_offset = remove_offset
        self.horizon = horizon

    def run(self):
        n_poles_range = range(2, kMaxModelOrder + 1)
        n_zeros_range = range(2, kMaxModelOrder + 1)
        delay_range = range(0, 6)

        combos = [
            (n_poles, n_zeros, delay)
            for n_poles in n_poles_range
            for n_zeros in n_zeros_range
            for delay in delay_range
            if n_poles >= n_zeros
        ]
        total = len(combos)
        best_pse = np.inf
        best_params = {}

        for i, (n_poles, n_zeros, delay) in enumerate(combos):
            pse = search_criterion(
                self.u,
                self.y,
                self.dt,
                n_poles,
                n_zeros,
                delay,
                self.f_hp,
                self.f_lp,
                self.method,
                self.remove_offset,
                self.horizon,
                self.validation,
            )
            if pse < best_pse:
                best_pse = pse
                best_params = {
                    "n_poles": n_poles,
                    "n_zeros": n_zeros,
                    "delay": delay,
                }
            self.progress.emit(i + 1, total)
            if self._cancel:
                break

        self.finished.emit(best_params, best_pse)


def thresholdColor(value, limit, limit_is_minimum):
    """Green when `value` respects `limit`, red when it violates it, None if unknown."""
    if value is None or not np.isfinite(value):
        return None
    respected = value >= limit if limit_is_minimum else value <= limit
    return ps.GOOD_TEXT if respected else ps.CRITICAL


kSensitivityLabels = {
    "S": "S: sensitivity",
    "T": "T: complementary sensitivity",
    "PS": "PS: load disturbance → output",
    "CS": "CS: measurement noise → control",
    "CSF": "CSF: setpoint → control",
}


def zPlaneGrid(f_nyquist):
    """Lines of constant damping ratio and natural frequency in the z-plane.

    Returns the lines as one NaN-separated curve, and the (x, y, text) labels.
    """
    lines = []
    labels = []

    # z = exp(s * dt) with s = wn * (-zeta + j * sqrt(1 - zeta^2)), drawn
    # up to the Nyquist frequency where the damped angle wd * dt reaches pi
    damped_angle = np.linspace(0, np.pi, 100)
    for zeta in np.arange(0.1, 1.0, 0.1):
        z = np.exp(-zeta / np.sqrt(1 - zeta**2) * damped_angle) * np.exp(
            1j * damped_angle
        )
        lines += [z, np.conj(z)]
        label_point = z[len(z) // 2]
        labels.append((label_point.real, label_point.imag, f"{zeta:.1f}"))

    zeta = np.linspace(0, 1, 100)
    for fraction in np.arange(0.1, 1.01, 0.1):
        z = np.exp(fraction * np.pi * (-zeta + 1j * np.sqrt(1 - zeta**2)))
        lines += [z, np.conj(z)]
        labels.append((z[0].real, z[0].imag, f"{fraction * f_nyquist:.0f}Hz"))

    curve = np.concatenate([np.append(line, np.nan) for line in lines])
    return curve.real, curve.imag, labels


def nanSeparated(branches):
    """Columns of branches as one curve, broken between columns."""
    breaks = np.full((1, branches.shape[1]), np.nan, dtype=branches.dtype)
    return np.vstack([branches, breaks]).T.ravel()


def showMarginLine(curve, x, y, color, style="-", width=2.0):
    curve.setData(x, y, pen=ps.pen(color or ps.INK, width, style))


def showMarginPoint(marker, x, y, color):
    marker.setData(
        [x],
        [y],
        pen=None,
        symbol="o",
        symbolSize=8,
        symbolPen=None,
        symbolBrush=color or ps.INK,
    )


def measuredSymbol(is_good, color_=ps.INK, poor_color=ps.MUTED):
    if is_good:
        return dict(symbol="o", symbolSize=5, symbolPen=None, symbolBrush=color_)
    return dict(
        symbol="o", symbolSize=5, symbolPen=ps.pen(poor_color), symbolBrush=None
    )


# Colors of the validation range in the data selection
kValidationMeasuredSymbols = {
    "measured_validation": measuredSymbol(True, ps.VIOLET),
    "measured_validation_poor": measuredSymbol(
        False, poor_color=ps.color(ps.VIOLET, 0.5)
    ),
}


@contextmanager
def signalsBlocked(*widgets):
    previous = [widget.blockSignals(True) for widget in widgets]
    try:
        yield
    finally:
        for widget, was_blocked in zip(widgets, previous):
            widget.blockSignals(was_blocked)


kSessionLoadNotes = (
    "Model result also sets the poles, zeros and delays. Data without Model "
    "result runs the identification. Tuning keeps the saved gains, even on "
    "another model or with the GMVC tab."
)


def gainLabel(gain):
    return gain if gain == "FF" else f"K{gain.lower()}"


def isNumber(value):
    try:
        float(value)
        return True
    except ValueError:
        return False


class Window(QDialog):
    def __init__(self, parent=None):
        super(Window, self).__init__(parent)
        self.setWindowFlags(Qt.Window)

        self.measured_step_info = None
        self.step_info_spinbox = {}
        self.step_info_measured_lbl = {}
        self.step_info = {
            "rise_time": 0.12,
            "overshoot": 10.0,
            "settling_time": 0.4,
        }
        self.file_name = None
        # Preset, signals and ranges of the log, as DataSelectionWindow restores them
        self.data_selection = None
        self.is_system_identified = False
        self.axis = 0
        self.dt = 0.005
        self.rise_time = 0.13
        self.damping_index = 0.0
        self.detune_coeff = 0.5
        self.gains = {"P": 0.01, "I": 0.0, "D": 0.0, "FF": 0.0}  # ideal form
        # Gains the tool set itself, from the log or by default: equal to
        # self.gains until the user tunes them
        self.untuned_gains = dict(self.gains)
        self.gain_form = "ideal"
        # Gain of one unit of the PX4 parameters, the units the PID tab shows
        self.gain_scale = 1.0
        self.t = []
        self.u = []
        self.y = []
        self.input = []
        self.true_airspeed = []
        self.reference = None
        # Separate LoggedData the model is judged on, None to judge it on the
        # estimation data
        self.validation = None
        self.flown_gains = None
        self.flown_gain_compression = 1.0
        self.flown_model_step_inputs = None
        self.flown_gain_form = None
        self.flown_options = {}
        self.num = []
        self.den = []
        self.sys_id_delays = 1
        self.sys_id_n_zeros = 2
        self.sys_id_n_poles = 2

        self.kDisturbanceTime = 1.0
        self.kMinGainMarginDb = 6.0
        self.kMinPhaseMarginDeg = 45.0
        # Equivalent to a peak sensitivity |S|max <= 2 (6dB)
        self.kMinModulusMargin = 0.5
        # The identified delay is an integer number of samples: the loop should
        # survive it being underestimated by one
        self.kMinDelayMarginSamples = 1.0
        self.kUnstableLoopText = "Unstable closed loop: margins do not apply"
        self.step_duration = 2.0
        self.disturbance_amplitude = -0.05
        self.step_sim_spinbox = {}

        self.hover_readouts = []
        # (loop, stability_margins, is_stable) not plotted yet on the hidden
        # robustness tab
        self.pending_robustness = None
        # (LoopModel, its stability margins) of the current gains
        self.checked_loop = None
        self.model_evidence = None
        self.prediction_fit = None
        self.model_check = None
        self.tuning_check = None
        # "Use anyway" of a bad model, until the next model
        self.is_model_check_overridden = False
        self.are_gains_struck = False
        self.general_plots = self.createGeneralPlots()
        self.robustness_plots = self.createRobustnessPlots()
        self.residual_plots = self.createResidualPlots()

        self.btn_select_data = QPushButton("Select data")
        self.btn_select_data.clicked.connect(self.loadLog)

        self.update_banner = UpdateBanner()
        self.update_banner.restartRequested.connect(self.restartWithSession)

        self.parameters_window = ParametersWindow(self)

        # set the layout
        layout_v = QVBoxLayout()
        layout_v.setMenuBar(self.parameters_window.logMenuBar())
        layout_v.addWidget(self.update_banner)
        layout_h = QHBoxLayout()
        left_menu = QVBoxLayout()
        left_menu.addWidget(self.btn_select_data)
        session_row = QHBoxLayout()
        self.btn_save_session = QPushButton("Save session…")
        self.btn_save_session.clicked.connect(self.saveSessionFile)
        session_row.addWidget(self.btn_save_session)
        self.btn_load_session = QPushButton("Load session…")
        self.btn_load_session.clicked.connect(self.loadSessionFile)
        session_row.addWidget(self.btn_load_session)
        left_menu.addLayout(session_row)

        id_params_group = QFormLayout()
        self.createPreprocessingWidget(id_params_group)
        self.createFindParamsButton(id_params_group)
        self.createModelOrderWidgets(id_params_group)
        self.createMethodWidget(id_params_group)
        self.createRunSysIdButton(id_params_group)
        self.createModelCheckWidget(id_params_group)
        self.createFitWidget(id_params_group)
        self.createStabilityWidget(id_params_group)

        left_menu.addLayout(id_params_group)

        layout_tf = self.createTfLayout()
        left_menu.addLayout(layout_tf)

        offset_group = QFormLayout()
        self.line_edit_offset = QDoubleSpinBox()
        self.line_edit_offset.setValue(0.0)
        self.line_edit_offset.setRange(-10000.0, 10000.0)
        self.line_edit_offset.textChanged.connect(self.onOffsetChanged)
        offset_group.addRow(QLabel("Offset"), self.line_edit_offset)
        left_menu.addLayout(offset_group)
        left_menu.addStretch(1)

        self.tuning_tabs = QTabWidget()

        self.tab_pid = QWidget()
        self.tab_pid.setLayout(self.createPidLayout())
        self.tuning_tabs.addTab(self.tab_pid, "PID")

        self.tab_gmvc = QWidget()
        self.tab_gmvc.setLayout(self.createGmvcLayout())
        self.tuning_tabs.addTab(self.tab_gmvc, "GMVC")
        # Next to the tabs: over the gains of both, without taking a row
        self.tuning_tabs.setCornerWidget(self.checks_corner, Qt.TopRightCorner)

        self.plot_tabs = QTabWidget()
        self.plot_tabs.addTab(self.general_plots, "General")
        self.plot_tabs.addTab(self.robustness_plots, "Robustness")
        self.plot_tabs.addTab(self.residual_plots, "Residuals")
        self.plot_tabs.currentChanged.connect(self.plotRobustness)

        layout_h.addLayout(left_menu)
        layout_h.addWidget(self.plot_tabs)
        layout_h.setStretch(1, 1)
        layout_v.addLayout(layout_h)
        layout_v.setStretch(1, 1)
        bottom_row = QHBoxLayout()
        bottom_row.addWidget(self.tuning_tabs, stretch=1)
        bottom_row.addWidget(self.createStepInfoGroup())
        layout_v.addLayout(bottom_row)
        self.setLayout(layout_v)

        # A QDialog clicks its first auto-default button on Enter, which a spin
        # box passes on after taking its value: "Select data" on every Enter
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

    def reset(self):
        self.measured_step_info = None
        for curve in self.generalCurves():
            curve.setData([], [])
        self.flown_model_step_inputs = None
        self.updateStepLegend()
        self.bode_margin_text.setLines([])
        self.showBodeBand(None)
        self.lbl_fit.setText("—")
        self.lbl_fit.setStyleSheet("")
        self.lbl_closed_loop_fit.setText("—")
        self.lbl_closed_loop_fit.setStyleSheet("")
        self.lbl_stability.setText("—")
        self.lbl_stability.setStyleSheet("")
        self.btn_stabilize.setVisible(False)
        self.is_system_identified = False
        self.pending_robustness = None
        self.prediction_fit = None
        self.forgetChecks()
        for curve in (*self.robustnessCurves(), *self.residualCurves()):
            curve.setData([], [])
        for text in (
            self.nyquist_margin_text,
            self.sensitivity_text,
            self.root_locus_text,
            self.residual_auto_text,
            self.residual_cross_text,
        ):
            text.setLines([])

    def createGeneralPlots(self):
        layout = pg.GraphicsLayoutWidget()

        io_plot = ps.addPlot(
            layout,
            0,
            0,
            colspan=2,
            title="Logged data",
            xlabel="Time (s)",
            ylabel="Amplitude",
        )
        ps.addLegend(io_plot)
        ps.xOnlyMouse(io_plot)
        self.input_curve = io_plot.plot(pen=ps.pen(ps.BLUE), name="Input")
        self.output_curve = io_plot.plot(pen=ps.pen(ps.ORANGE), name="Output")
        self.model_curve = io_plot.plot(pen=ps.pen(ps.AQUA), name="Model")
        self.hover_readouts.append(ps.HoverReadout(io_plot, "t = {:.3f} s"))

        pz_plot = ps.addPlot(
            layout, 1, 0, title="Pole-Zero Map", xlabel="Real", ylabel="Imag"
        )
        ps.lockAspect(pz_plot)
        unit_circle = np.exp(1j * np.linspace(0, 2 * np.pi, 200))
        pz_plot.plot(
            unit_circle.real, unit_circle.imag, pen=ps.pen(ps.INK_SECONDARY, 1, "--")
        )
        ps.addReferenceLine(pz_plot, 0, angle=0)
        ps.addReferenceLine(pz_plot, 0, angle=90)
        self.pole_markers = pz_plot.plot(
            pen=None, symbol="x", symbolSize=12, symbolPen=None, symbolBrush=ps.BLUE
        )
        self.zero_markers = pz_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=10,
            symbolPen=ps.pen(ps.BLUE, 2),
            symbolBrush=None,
        )
        pz_plot.getViewBox().setDefaultRange((-1.5, 1.5), (-1.5, 1.5))

        bode_mag_plot = ps.addPlot(layout, 1, 1, title="Bode", ylabel="Magnitude (dB)")
        bode_mag_plot.setLogMode(x=True)
        self.bode_legend = ps.addLegend(bode_mag_plot, "bottom-left")
        ps.addReferenceLine(bode_mag_plot, 0, angle=0)
        ps.addReferenceLine(bode_mag_plot, -3, angle=0, color_=ps.MUTED, style="--")
        self.bode_mag_curves = {
            "open": bode_mag_plot.plot(pen=ps.pen(ps.BLUE), name="Open-loop"),
            "closed": bode_mag_plot.plot(pen=ps.pen(ps.ORANGE), name="Closed-loop"),
            "plant": bode_mag_plot.plot(pen=ps.pen(ps.AQUA), name="Plant model"),
            "measured": bode_mag_plot.plot(
                pen=None, name="Plant measured", **measuredSymbol(is_good=True)
            ),
            "measured_poor": bode_mag_plot.plot(
                pen=None,
                name=html.escape(f"γ² < {kMinGoodCoherence}"),
                **measuredSymbol(is_good=False),
            ),
            **{
                key: bode_mag_plot.plot(pen=None, **symbol)
                for key, symbol in kValidationMeasuredSymbols.items()
            },
        }
        self.hover_readouts.append(
            ps.HoverReadout(bode_mag_plot, "f = {:.3g} Hz", "{:.1f} dB")
        )

        step_plot = ps.addPlot(
            layout,
            2,
            0,
            title="Closed-loop step response",
            xlabel="Time (s)",
            ylabel="Amplitude (rad/s)",
        )
        ps.xOnlyMouse(step_plot)
        self.step_legend = ps.addLegend(step_plot, "bottom-right")
        self.step_reference_curve = step_plot.plot(pen=ps.pen(ps.INK, 1, "--"))
        self.flown_step_response_curve = step_plot.plot(pen=ps.pen(ps.ORANGE, 1.5))
        self.flown_model_step_curve = step_plot.plot(pen=ps.pen(ps.MUTED, 1.5, "--"))
        self.step_response_curve = step_plot.plot(pen=ps.pen(ps.BLUE, 2), name="Model")
        envelope_pen = ps.pen(ps.CRITICAL, 1, "--")
        self.overshoot_limit_curve = step_plot.plot(pen=envelope_pen)
        self.settling_time_curve = step_plot.plot(pen=envelope_pen)
        self.hover_readouts.append(ps.HoverReadout(step_plot, "t = {:.3f} s"))

        bode_phase_plot = ps.addPlot(
            layout,
            2,
            1,
            xlabel="Frequency (Hz)",
            ylabel="Phase (deg)",
        )
        bode_phase_plot.setLogMode(x=True)
        bode_phase_plot.setXLink(bode_mag_plot)
        self.bode_phase_curves = {
            "open": bode_phase_plot.plot(pen=ps.pen(ps.BLUE)),
            "closed": bode_phase_plot.plot(pen=ps.pen(ps.ORANGE)),
            "plant": bode_phase_plot.plot(pen=ps.pen(ps.AQUA)),
            "measured": bode_phase_plot.plot(pen=None, **measuredSymbol(is_good=True)),
            "measured_poor": bode_phase_plot.plot(
                pen=None, **measuredSymbol(is_good=False)
            ),
            **{
                key: bode_phase_plot.plot(pen=None, **symbol)
                for key, symbol in kValidationMeasuredSymbols.items()
            },
        }
        self.bode_margin_text = ps.CornerText(bode_phase_plot, "top-left")
        self.hover_readouts.append(
            ps.HoverReadout(bode_phase_plot, "f = {:.3g} Hz", "{:.1f} deg")
        )
        self.bode_bands = [
            ps.addBand(plot) for plot in (bode_mag_plot, bode_phase_plot)
        ]
        # Not a curve: the legend sample of the bands
        self.bode_band_sample = bode_mag_plot.plot(
            pen=None, fillLevel=0.0, fillBrush=self.bode_bands[0].brush
        )

        # Qt shares the free space evenly on top of each column's preferred
        # width, so only equal preferred widths give equal columns
        column_width = max(
            plot.effectiveSizeHint(Qt.PreferredSize).width()
            for plot in (pz_plot, step_plot, bode_mag_plot, bode_phase_plot)
        )
        for column in range(2):
            layout.ci.layout.setColumnPreferredWidth(column, column_width)

        self.io_plot = io_plot
        self.pz_plot = pz_plot
        self.step_plot = step_plot
        self.bode_mag_plot = bode_mag_plot
        self.bode_phase_plot = bode_phase_plot
        return layout

    def generalCurves(self):
        return [
            self.input_curve,
            self.output_curve,
            self.model_curve,
            self.pole_markers,
            self.zero_markers,
            *self.bode_mag_curves.values(),
            *self.bode_phase_curves.values(),
            self.step_reference_curve,
            self.flown_step_response_curve,
            self.step_response_curve,
            self.flown_model_step_curve,
            self.overshoot_limit_curve,
            self.settling_time_curve,
        ]

    def createRobustnessPlots(self):
        layout = pg.GraphicsLayoutWidget()
        unit_circle = np.exp(1j * np.linspace(0, 2 * np.pi, 200))

        nyquist_plot = ps.addPlot(
            layout, 0, 0, title="Nyquist", xlabel="Real", ylabel="Imaginary"
        )
        ps.lockAspect(nyquist_plot)
        nyquist_legend = ps.addLegend(nyquist_plot, "bottom-right")
        nyquist_plot.plot(
            unit_circle.real, unit_circle.imag, pen=ps.pen(ps.INK_SECONDARY, 1, ":")
        )
        radius = self.kMinModulusMargin
        forbidden_region = QGraphicsEllipseItem(
            -1 - radius, -radius, 2 * radius, 2 * radius
        )
        forbidden_region.setPen(pg.mkPen(None))
        forbidden_region.setBrush(ps.color(ps.CRITICAL, 0.1))
        nyquist_plot.addItem(forbidden_region)
        # The ellipse has no legend sample: a filled square stands for it
        nyquist_legend.addItem(
            pg.ScatterPlotItem(
                symbol="s", size=10, pen=None, brush=ps.color(ps.CRITICAL, 0.25)
            ),
            f"Modulus margin &lt; {radius}",
        )
        ps.addReferenceLine(nyquist_plot, 0, angle=0)
        ps.addReferenceLine(nyquist_plot, 0, angle=90)
        self.nyquist_curve = nyquist_plot.plot(pen=ps.pen(ps.BLUE), name="Open-loop")
        self.nyquist_mirror_curve = nyquist_plot.plot(pen=ps.pen(ps.BLUE, 1, "--"))
        nyquist_plot.plot(
            [-1],
            [0],
            pen=None,
            symbol="+",
            symbolSize=14,
            symbolPen=None,
            symbolBrush=ps.INK,
        )
        self.nyquist_margin_items = {
            key: nyquist_plot.plot()
            for key in (
                "gain_line",
                "gain_point",
                "phase_arc",
                "phase_point",
                "modulus_circle",
                "modulus_line",
                "modulus_point",
                "disk",
            )
        }
        self.nyquist_margin_text = ps.CornerText(nyquist_plot, "top-left")
        nyquist_plot.getViewBox().setDefaultRange((-3, 1.5), (-2, 2))

        sensitivity_plot = ps.addPlot(
            layout,
            0,
            1,
            rowspan=2,
            title="Sensitivity functions",
            xlabel="Frequency (Hz)",
            ylabel="Magnitude (dB)",
        )
        sensitivity_plot.setLogMode(x=True)
        sensitivity_plot.showGrid(x=True, y=True, alpha=0.3)
        ps.addLegend(sensitivity_plot, "bottom-left")
        self.sensitivity_curves = {
            key: sensitivity_plot.plot(pen=ps.pen(color), name=label)
            for (key, label), color in zip(kSensitivityLabels.items(), ps.SERIES)
        }
        max_sensitivity_db = -20 * np.log10(self.kMinModulusMargin)
        self.max_sensitivity_curve = sensitivity_plot.plot(
            pen=ps.pen(ps.CRITICAL, 1, "--"),
            name=f"Max |S| ({max_sensitivity_db:.0f}dB)",
        )
        ps.addReferenceLine(sensitivity_plot, 0, angle=0)
        self.sensitivity_peak_marker = sensitivity_plot.plot(
            pen=None, symbol="o", symbolSize=8, symbolPen=None
        )
        self.sensitivity_text = ps.CornerText(sensitivity_plot, "top-left")
        self.hover_readouts.append(
            ps.HoverReadout(sensitivity_plot, "f = {:.3g} Hz", "{:.1f} dB")
        )
        ps.linkXRanges(sensitivity_plot.getViewBox(), self.bode_mag_plot.getViewBox())

        root_locus_plot = ps.addPlot(
            layout, 1, 0, title="Root locus (Kp)", xlabel="Real", ylabel="Imaginary"
        )
        ps.lockAspect(root_locus_plot)
        self.root_locus_legend = ps.addLegend(root_locus_plot, "bottom-left")
        self.z_grid_curve = root_locus_plot.plot(
            pen=ps.pen(ps.MUTED, 1, alpha=0.5), connect="finite"
        )
        self.z_grid_labels = []
        self.z_grid_f_nyquist = None
        root_locus_plot.plot(
            unit_circle.real, unit_circle.imag, pen=ps.pen(ps.INK_SECONDARY, 1, ":")
        )
        ps.addReferenceLine(root_locus_plot, 0, angle=0)
        ps.addReferenceLine(root_locus_plot, 0, angle=90)
        self.loci_curve = root_locus_plot.plot(pen=ps.pen(ps.BLUE), connect="finite")
        self.open_loop_pole_markers = root_locus_plot.plot(
            pen=None, symbol="x", symbolSize=10, symbolPen=None, symbolBrush=ps.BLUE
        )
        self.open_loop_zero_markers = root_locus_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=9,
            symbolPen=ps.pen(ps.BLUE, 1.5),
            symbolBrush=None,
        )
        self.closed_loop_pole_markers = root_locus_plot.plot(
            pen=None, symbol="s", symbolSize=8, symbolPen=None
        )
        self.stability_limit_pole_markers = root_locus_plot.plot(
            pen=None,
            symbol="d",
            symbolSize=10,
            symbolPen=ps.pen(ps.ORANGE, 1.5),
            symbolBrush=None,
        )
        self.root_locus_text = ps.CornerText(root_locus_plot, "top-left")
        root_locus_plot.getViewBox().setDefaultRange((-1.1, 1.1), (-1.1, 1.1))

        self.nyquist_plot = nyquist_plot
        self.sensitivity_plot = sensitivity_plot
        self.root_locus_plot = root_locus_plot
        return layout

    def rootLocusMarkers(self):
        return [
            self.loci_curve,
            self.open_loop_pole_markers,
            self.open_loop_zero_markers,
            self.closed_loop_pole_markers,
            self.stability_limit_pole_markers,
        ]

    def robustnessCurves(self):
        return [
            self.nyquist_curve,
            self.nyquist_mirror_curve,
            *self.nyquist_margin_items.values(),
            *self.sensitivity_curves.values(),
            self.max_sensitivity_curve,
            self.sensitivity_peak_marker,
            *self.rootLocusMarkers(),
        ]

    def createResidualPlots(self):
        layout = pg.GraphicsLayoutWidget()
        self.residual_auto_curves = self.addCorrelationPlot(
            layout,
            0,
            "Residual autocorrelation",
            "e(t) with e(t - lag)",
            1,
            "<b>Are the residuals white?</b><br>"
            "The residual e is the one-step prediction error of the model on "
            "the validation data (offset removed, HP/LP filtered).<br>"
            "<b>Inside the dashed 99% bounds:</b> the model leaves nothing "
            "predictable, as least squares assumes.<br>"
            "<b>Outside:</b> noise the model does not explain, which biases the "
            "fit. Stems of one sign over many lags are a slow drift: try the "
            "HP filter.",
        )
        self.residual_cross_curves = self.addCorrelationPlot(
            layout,
            1,
            "Residual-input cross-correlation",
            "e(t) with u(t - lag)",
            -kResidualLags,
            "<b>Does the input still explain the residuals?</b><br>"
            "<b>Lags &gt; 0</b>, past inputs: stems outside the dashed 99% "
            "bounds are dynamics the model misses, such as a wrong delay (a "
            "peak at the missed lag) or too few poles or zeros.<br>"
            "<b>Lags ≤ 0</b>, current and future inputs: the controller "
            "reacting to the residuals. Expected in closed loop, not a model "
            "error.",
        )
        self.residual_auto_text = ps.CornerText(
            self.residual_auto_curves["plot"], "top-right"
        )
        self.residual_cross_text = ps.CornerText(
            self.residual_cross_curves["plot"], "top-right"
        )
        return layout

    @staticmethod
    def addCorrelationPlot(layout, row, title, ylabel, min_lag, info):
        plot = ps.addPlot(
            layout,
            row,
            0,
            title=title,
            xlabel="Lag (samples)",
            ylabel=ylabel,
            info=info,
        )
        ps.xOnlyMouse(plot)
        ps.addReferenceLine(plot, 0, angle=0)
        curves = {
            "plot": plot,
            "stems": plot.plot(pen=ps.pen(ps.BLUE), connect="pairs"),
            "points": plot.plot(
                pen=None, symbol="o", symbolSize=5, symbolPen=None, symbolBrush=ps.BLUE
            ),
            "bounds": plot.plot(pen=ps.pen(ps.CRITICAL, 1, "--"), connect="pairs"),
        }
        # Y fits the stems and the bounds, leaving room for the corner text
        plot.getViewBox().setDefaultPadding(0.15)
        plot.getViewBox().setDefaultRange((min_lag - 1, kResidualLags + 1))
        return curves

    def residualCurves(self):
        return [
            curves[key]
            for curves in (self.residual_auto_curves, self.residual_cross_curves)
            for key in ("stems", "points", "bounds")
        ]

    def plotResiduals(self):
        data = self.validationData()
        if len(data.u) == 0:
            return
        auto, cross, bound = residual_correlations(
            self.num,
            self.den,
            self.sys_id_delays,
            *self.preprocessed(data.u, data.y),
            kResidualLags,
        )
        lags = np.arange(-kResidualLags, kResidualLags + 1)
        self.plotCorrelation(
            self.residual_auto_curves, lags[kResidualLags + 1 :], auto[1:], bound
        )
        self.plotCorrelation(self.residual_cross_curves, lags, cross, bound)

        def outside(correlation):
            return (
                f"{np.count_nonzero(np.abs(correlation) > bound)} of {len(correlation)}"
            )

        self.residual_auto_text.setLines(
            [(f"Outside the 99% bounds: {outside(auto[1:])} lags", ps.INK_SECONDARY)]
        )
        self.residual_cross_text.setLines(
            [
                (
                    f"Missed dynamics, lags > 0: {outside(cross[lags > 0])} outside",
                    ps.INK_SECONDARY,
                ),
                (
                    f"Feedback, lags ≤ 0: {outside(cross[lags <= 0])} outside",
                    ps.INK_SECONDARY,
                ),
            ]
        )

    def preprocessed(self, u, y):
        """u and y as the model is fitted to them."""
        sys_id = SystemIdentification(dt=self.dt)
        sys_id.f_hp = self.f_hp_spinbox.value()
        sys_id.f_lp = self.f_lp_spinbox.value()
        sys_id.remove_offset = self.remove_offset_box.isChecked()
        return sys_id.preprocess(u, y)

    @staticmethod
    def plotCorrelation(curves, lags, correlation, bound):
        stems_y = np.column_stack((np.zeros_like(correlation), correlation)).ravel()
        curves["stems"].setData(np.repeat(lags, 2), stems_y)
        curves["points"].setData(lags, correlation)
        x_ends = [lags[0], lags[-1]]
        curves["bounds"].setData(x_ends * 2, [bound, bound, -bound, -bound])

    def createModelOrderWidgets(self, layout):
        self.line_edit_zeros = QSpinBox()
        self.line_edit_zeros.setValue(self.sys_id_n_zeros)
        self.line_edit_zeros.setRange(0, kMaxModelOrder)
        self.line_edit_zeros.valueChanged.connect(self.onZerosChanged)
        layout.addRow(QLabel("Zeros"), self.line_edit_zeros)
        self.line_edit_poles = QSpinBox()
        self.line_edit_poles.setValue(self.sys_id_n_poles)
        self.line_edit_poles.setRange(0, kMaxModelOrder)
        self.line_edit_poles.valueChanged.connect(self.onPolesChanged)
        layout.addRow(QLabel("Poles"), self.line_edit_poles)
        self.line_edit_delays = QSpinBox()
        self.line_edit_delays.setValue(self.sys_id_delays)
        self.line_edit_delays.setRange(0, 1000)
        self.line_edit_delays.valueChanged.connect(self.onDelaysChanged)
        layout.addRow(QLabel("Delays"), self.line_edit_delays)

    def createMethodWidget(self, layout):
        self.id_method_combo = QComboBox()
        self.id_method_combo.addItems(["OLS", "RLS"])
        self.id_method_combo.currentIndexChanged.connect(
            lambda: self.btn_run_sys_id.setEnabled(True)
        )
        layout.addRow(QLabel("Method"), self.id_method_combo)

    def createPreprocessingWidget(self, layout):
        preproc_group = QGroupBox("Pre-processing")
        preproc_form = QFormLayout()
        self.remove_offset_box = QCheckBox("Remove offset")
        self.remove_offset_box.setToolTip(
            "Remove the mean of the input and output before the identification: "
            "the ARX model has no constant term to fit an operating point offset"
        )
        self.remove_offset_box.setChecked(True)
        self.remove_offset_box.stateChanged.connect(
            lambda: self.btn_run_sys_id.setEnabled(True)
        )
        preproc_form.addRow(self.remove_offset_box)
        self.f_hp_spinbox = QDoubleSpinBox()
        self.f_hp_spinbox.setRange(0.0, 50.0)
        self.f_hp_spinbox.setSingleStep(0.1)
        self.f_hp_spinbox.setDecimals(1)
        self.f_hp_spinbox.setValue(0.0)
        self.f_hp_spinbox.valueChanged.connect(
            lambda: self.btn_run_sys_id.setEnabled(True)
        )
        preproc_form.addRow(QLabel("HP cutoff (Hz)"), self.f_hp_spinbox)
        self.f_lp_spinbox = QDoubleSpinBox()
        self.f_lp_spinbox.setRange(1.0, 200.0)
        self.f_lp_spinbox.setSingleStep(1.0)
        self.f_lp_spinbox.setDecimals(1)
        self.f_lp_spinbox.setValue(30.0)
        self.f_lp_spinbox.valueChanged.connect(
            lambda: self.btn_run_sys_id.setEnabled(True)
        )
        preproc_form.addRow(QLabel("LP cutoff (Hz)"), self.f_lp_spinbox)
        input_scale_group = QGroupBox("Input scaling")
        input_scale_group.setToolTip(
            "Scale the input to identify a model at trim airspeed (requires true airspeed data)"
        )
        input_scale_form = QFormLayout()
        self.input_scale_combo = QComboBox()
        self.input_scale_combo.setEditable(False)
        self.input_scale_choices = ["True airspeed^2", "True airspeed", "None"]
        self.input_scale_combo.addItems(self.input_scale_choices)
        self.input_scale_combo.setEnabled(False)
        self.input_scale_combo.currentIndexChanged.connect(self.selectInputScale)
        input_scale_form.addRow(self.input_scale_combo)
        self.line_edit_trim = QDoubleSpinBox()
        self.trim_airspeed = 20.0
        self.line_edit_trim.setValue(self.trim_airspeed)
        self.line_edit_trim.setRange(0.0, 100.0)
        self.line_edit_trim.textChanged.connect(self.onTrimChanged)
        self.line_edit_trim.setEnabled(False)
        input_scale_form.addRow(QLabel("Trim airspeed"), self.line_edit_trim)
        input_scale_group.setLayout(input_scale_form)
        preproc_form.addRow(input_scale_group)
        preproc_group.setLayout(preproc_form)
        layout.addRow(preproc_group)

    def createRunSysIdButton(self, layout):
        self.btn_run_sys_id = QPushButton("Run identification")
        self.btn_run_sys_id.clicked.connect(self.onSysIdClicked)
        self.btn_run_sys_id.setEnabled(False)
        layout.addRow(self.btn_run_sys_id)

    def createFindParamsButton(self, layout):
        self.btn_find_params = QPushButton("Find parameters")
        self.btn_find_params.clicked.connect(self.onFindParamsClicked)
        self.btn_find_params.setEnabled(False)
        layout.addRow(self.btn_find_params)

    def createModelCheckWidget(self, layout):
        self.model_check_badge = CheckBadge(kModel)
        self.model_check_badge.clicked.connect(lambda: self.showChecksPanel(kModel))
        name_label = QLabel("Model check ⓘ")
        name_label.setToolTip(kModelCheckHint)
        layout.addRow(name_label, self.model_check_badge)

        self.checks_panel = ChecksPanel(self)
        self.checks_panel.evidenceRequested.connect(self.showEvidence)
        self.checks_corner = ChecksCorner()
        self.checks_banner = self.checks_corner.banner
        self.checks_banner.detailsRequested.connect(self.showChecksPanel)
        self.checks_banner.overrideRequested.connect(self.overrideModelCheck)
        self.tuning_check_badge = self.checks_corner.tuning_badge
        self.tuning_check_badge.clicked.connect(lambda: self.showChecksPanel(kTuning))

    def createFitWidget(self, layout):
        self.horizon_spinbox = QDoubleSpinBox()
        self.horizon_spinbox.setRange(0.001, 10.0)
        self.horizon_spinbox.setSingleStep(0.01)
        self.horizon_spinbox.setDecimals(3)
        self.horizon_spinbox.setValue(kDefaultPredictionHorizon)
        self.horizon_spinbox.valueChanged.connect(self.updatePredictionFit)
        self.addHintedRow(
            layout,
            "Prediction horizon (s)",
            self.horizon_spinbox,
            "How far ahead the model predicts the output for the prediction fit. "
            "About the time scale of the loop: a longer horizon makes the "
            "prediction fit a simulation, which drifts for a model with an "
            "integrator (e.g. a rate loop).",
        )
        self.lbl_fit = QLabel("—")
        self.addHintedRow(
            layout,
            "Prediction fit",
            self.lbl_fit,
            "Output predicted one horizon ahead by the model, from the logged "
            "input and the logged output up to then, compared with the logged "
            "output (100% is a perfect match), on the validation data.<br><br>"
            "The model curve is the simulation from the logged input alone: it "
            "can drift away from the output while the prediction fit is good.",
        )
        self.lbl_closed_loop_fit = QLabel("—")
        self.addHintedRow(
            layout,
            "Closed-loop fit",
            self.lbl_closed_loop_fit,
            "Logged reference replayed through the model and the controller "
            "gains flown in the log, compared with the logged output (100% is a "
            "perfect match), on the validation data.<br><br>"
            "Needs a preset with a <i>reference</i> and <i>gains</i> whose "
            "parameters are in the log, otherwise shows —.",
        )

    @staticmethod
    def addHintedRow(layout, name, value_label, hint):
        name_label = QLabel(f"{name} ⓘ")
        for label in (name_label, value_label):
            label.setToolTip(hint)
        layout.addRow(name_label, value_label)

    def createStabilityWidget(self, layout):
        self.lbl_stability = QLabel("—")
        self.btn_stabilize = QPushButton("Stabilize")
        self.btn_stabilize.setVisible(False)
        self.btn_stabilize.setToolTip(
            "Reflects unstable poles inside the unit circle (p → 1/p*)"
        )
        self.btn_stabilize.clicked.connect(self.stabilizeModel)
        stability_row = QHBoxLayout()
        stability_row.addWidget(self.lbl_stability)
        stability_row.addWidget(self.btn_stabilize)
        layout.addRow(QLabel("Stability"), stability_row)

    def createTfLayout(self):
        layout_tf = QVBoxLayout()
        self.t_coeffs = QTableWidget()
        self.t_coeffs.setColumnCount(1)
        self.t_coeffs.setHorizontalHeaderLabels(["Coefficients"])
        self.t_coeffs.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.t_coeffs.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.t_coeffs.itemChanged.connect(self.onModelChanged)

        # Place in horizontal layout to center it properly
        self.updateCoeffTable()
        layout_coeff = QHBoxLayout()
        layout_coeff.addWidget(self.t_coeffs)
        layout_tf.addLayout(layout_coeff)

        layout_dt = QFormLayout()
        self.line_edit_dt = QLineEdit("0.0")
        self.line_edit_dt.textChanged.connect(self.onModelChanged)
        layout_dt.addRow(QLabel("dt"), self.line_edit_dt)
        layout_tf.addLayout(layout_dt)

        self.btn_update_model = QPushButton("Update model")
        self.btn_update_model.setEnabled(False)
        self.btn_update_model.clicked.connect(self.updateModel)
        layout_tf.addWidget(self.btn_update_model)
        return layout_tf

    def updateCoeffTable(self):
        self.t_coeffs.setRowCount(self.sys_id_n_poles + self.sys_id_n_zeros + 1)
        self.t_coeffs.clearContents()

        labels = []

        for i in range(self.sys_id_n_poles):
            labels.append("a{}".format(i + 1))

        for i in range(self.sys_id_n_zeros + 1):
            labels.append("b{}".format(i))

        self.t_coeffs.setVerticalHeaderLabels(labels)
        rows_shown = min(self.t_coeffs.rowCount(), kMaxCoefficientRowsShown)
        scroll_bar_width = 0
        if rows_shown < self.t_coeffs.rowCount():
            scroll_bar_width = self.t_coeffs.style().pixelMetric(
                QStyle.PM_ScrollBarExtent
            )
        self.t_coeffs.setFixedWidth(120 + scroll_bar_width)
        self.t_coeffs.setFixedHeight(
            rows_shown * self.t_coeffs.verticalHeader().defaultSectionSize()
            + self.t_coeffs.horizontalHeader().height()
            + 2
        )

    def selectInputScale(self, index):
        self.btn_run_sys_id.setEnabled(True)
        self.plotInputOutput()

    def onModelChanged(self):
        self.btn_update_model.setEnabled(True)

    def onTrimChanged(self):
        try:
            self.trim_airspeed = float(self.line_edit_trim.text())
        except ValueError:
            self.trim_airspeed = 0
            self.line_edit_trim.setValue(self.trim_airspeed)

        self.btn_run_sys_id.setEnabled(True)
        self.plotInputOutput()

    def onOffsetChanged(self):
        self.plotInputOutput()

    def onDelaysChanged(self):
        self.btn_run_sys_id.setEnabled(True)

    def onPolesChanged(self):
        self.sys_id_n_poles = self.line_edit_poles.value()
        self.updateCoeffTable()
        self.btn_run_sys_id.setEnabled(True)

    def onZerosChanged(self):
        self.sys_id_n_zeros = self.line_edit_zeros.value()
        self.updateCoeffTable()
        self.btn_run_sys_id.setEnabled(True)

    def onSysIdClicked(self):
        n_poles = self.line_edit_poles.value()
        n_zeros = self.line_edit_zeros.value()
        self.sys_id_delays = self.line_edit_delays.value()

        if n_poles < n_zeros:
            n_poles = n_zeros
            self.printImproperTfError()

        else:
            self.sys_id_n_zeros = n_zeros
            self.sys_id_n_poles = n_poles
            self.runIdentification()
            self.computeController()

    def onFindParamsClicked(self):
        if (
            hasattr(self, "_param_search_worker")
            and self._param_search_worker.isRunning()
        ):
            self._param_search_worker._cancel = True
            return
        self.btn_find_params.setText("Cancel (0%)")
        validation = None
        if self.validation is not None:
            validation = (self.validation.u.copy(), self.validation.y.copy())
        self._param_search_worker = ParamSearchWorker(
            self.u.copy(),
            self.y.copy(),
            self.dt,
            self.f_hp_spinbox.value(),
            self.f_lp_spinbox.value(),
            self.id_method_combo.currentText(),
            remove_offset=self.remove_offset_box.isChecked(),
            horizon=self.predictionHorizon(),
            validation=validation,
        )
        self._param_search_worker.progress.connect(self.onParamSearchProgress)
        self._param_search_worker.finished.connect(self.onParamSearchFinished)
        self._param_search_worker.start()

    def onParamSearchProgress(self, current, total):
        self.btn_find_params.setText(f"Cancel ({100 * current // total}%)")

    def onParamSearchFinished(self, best_params, best_pse):
        self.line_edit_poles.setValue(best_params["n_poles"])
        self.line_edit_zeros.setValue(best_params["n_zeros"])
        self.line_edit_delays.setValue(best_params["delay"])
        self.btn_find_params.setText("Find parameters")
        self.btn_find_params.setEnabled(True)
        self.onSysIdClicked()

    def printImproperTfError(self):
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Critical)
        msg.setWindowTitle("Error")
        msg.setText("Transfer function must be proper, set Poles >= Zeros")
        msg.exec_()

    def createPidLayout(self):
        self.gain_slider = {}
        self.gain_edit = {form: {} for form in kGainFormLabels}

        def make_slider_callback(gain):
            return lambda: self.updateGainFromSlider(gain)

        def make_edit_callback(form, gain):
            return lambda: self.updateGainFromEdit(form, gain)

        def make_form_callback(form):
            return lambda checked: checked and self.setGainForm(form)

        layout_pid = QGridLayout()

        layout_options = QHBoxLayout()
        self.pid_no_zero_box = QCheckBox("PI no-zero", self)
        self.pid_no_zero_box.setChecked(False)
        self.pid_no_zero_box.stateChanged.connect(self.computeController)
        layout_options.addWidget(self.pid_no_zero_box)

        self.negate_control_box = QCheckBox("Negate control output", self)
        self.negate_control_box.setChecked(False)
        self.negate_control_box.stateChanged.connect(self.updateClosedLoop)
        for box in (self.pid_no_zero_box, self.negate_control_box):
            box.toggled.connect(lambda: self.updateReloadButton())
        layout_options.addWidget(self.negate_control_box)

        self.lbl_gain_scale = QLabel()
        self.lbl_gain_scale.setToolTip(
            "Gains shown in the units of the PX4 parameters (preset gain scale)"
        )
        self.lbl_gain_scale.setVisible(False)
        layout_options.addWidget(self.lbl_gain_scale)
        layout_pid.addLayout(layout_options, 0, 1)

        self.btn_reload_gains = QToolButton()
        self.btn_reload_gains.setIcon(
            self.style().standardIcon(QStyle.SP_BrowserReload)
        )
        self.btn_reload_gains.setToolTip(kReloadGainsHint)
        self.btn_reload_gains.setEnabled(False)
        self.btn_reload_gains.clicked.connect(self.reloadFlownController)
        layout_pid.addWidget(self.btn_reload_gains, 0, 0)

        self.gain_form_radio = {}
        for column, (form, label) in enumerate(kGainFormLabels.items(), start=2):
            self.gain_form_radio[form] = QRadioButton(label)
            layout_pid.addWidget(self.gain_form_radio[form], 0, column)

        for row, gain in enumerate(self.gains.keys(), start=1):
            layout_pid.addWidget(QLabel(gainLabel(gain)), row, 0)

            self.gain_slider[gain] = DoubleSlider(Qt.Horizontal)
            self.gain_slider[gain].valueChanged.connect(make_slider_callback(gain))
            layout_pid.addWidget(self.gain_slider[gain], row, 1)

            for column, form in enumerate(kGainFormLabels, start=2):
                edit = QLineEdit()
                edit.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
                edit.setMinimumWidth(0)
                edit.setMinimumSize(0, 0)
                edit.setAlignment(Qt.AlignCenter)
                edit.textChanged.connect(make_edit_callback(form, gain))
                layout_pid.addWidget(edit, row, column)
                self.gain_edit[form][gain] = edit

        for form, radio in self.gain_form_radio.items():
            radio.toggled.connect(make_form_callback(form))
        self.gain_form_radio["ideal"].setChecked(True)

        return layout_pid

    def createStepInfoGroup(self):
        specs = {
            "rise_time": ("Rise time", 0.12, 0.01, 2.0, 0.01, "s"),
            "overshoot": ("Overshoot", 10.0, 0.0, 100.0, 0.5, "%"),
            "settling_time": ("Settling time", 0.4, 0.01, 5.0, 0.01, "s"),
        }
        group = QGroupBox("Step info")
        grid = QGridLayout()
        grid.addWidget(QLabel("Max"), 0, 1)
        grid.addWidget(QLabel("Measured"), 0, 2)
        for row, (key, (label, default, lo, hi, step, unit)) in enumerate(
            specs.items(), start=1
        ):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
            sb.setDecimals(
                len(str(step).rstrip("0").split(".")[-1]) if "." in str(step) else 0
            )
            sb.setValue(default)
            sb.valueChanged.connect(self.onStepInfoChanged)
            self.step_info_spinbox[key] = sb

            measured_lbl = QLabel("—")
            self.step_info_measured_lbl[key] = measured_lbl

            grid.addWidget(QLabel(label + " (" + unit + ")"), row, 0)
            grid.addWidget(sb, row, 1)
            grid.addWidget(measured_lbl, row, 2)

        btn_plot_options = QPushButton("Plot options")
        btn_plot_options.setMenu(self.createPlotOptionsMenu(btn_plot_options))
        grid.addWidget(btn_plot_options, len(specs) + 1, 0, 1, 3)

        group.setLayout(grid)
        return group

    def createPlotOptionsMenu(self, parent):
        sim_specs = {
            "step_duration": (
                "Plot duration",
                self.step_duration,
                0.1,
                20.0,
                1.0,
                1,
                "s",
            ),
            "disturbance_time": (
                "Disturbance time",
                self.kDisturbanceTime,
                0.0,
                20.0,
                1.0,
                1,
                "s",
            ),
            "disturbance_amplitude": (
                "Disturbance ampl.",
                self.disturbance_amplitude,
                -1.0,
                1.0,
                0.1,
                2,
                "",
            ),
        }
        menu = QMenu(parent)
        content = QWidget(menu)
        form = QFormLayout(content)
        for key, (label, default, lo, hi, step, decimals, unit) in sim_specs.items():
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
            sb.setDecimals(decimals)
            sb.setValue(default)
            sb.valueChanged.connect(self.onStepSimChanged)
            self.step_sim_spinbox[key] = sb

            unit_str = " (" + unit + ")" if unit else ""
            form.addRow(label + unit_str, sb)

        action = QWidgetAction(menu)
        action.setDefaultWidget(content)
        menu.addAction(action)
        return menu

    def onStepSimChanged(self):
        self.step_duration = self.step_sim_spinbox["step_duration"].value()
        self.kDisturbanceTime = self.step_sim_spinbox["disturbance_time"].value()
        self.disturbance_amplitude = self.step_sim_spinbox[
            "disturbance_amplitude"
        ].value()
        self.updateClosedLoop()

    def onStepInfoChanged(self):
        for key in self.step_info:
            self.step_info[key] = self.step_info_spinbox[key].value()
        self.updateStepInfoEnvelope()

    def updateStepInfoEnvelope(self):
        if not self.is_system_identified:
            return

        step_info = self.step_info
        y_limit = 1.0 + step_info["overshoot"] / 100.0
        self.overshoot_limit_curve.setData([0, self.step_duration], [y_limit, y_limit])
        settling_time = step_info["settling_time"]
        self.settling_time_curve.setData([settling_time, settling_time], [0, 1.0])

        measured_map = {
            "rise_time": ("RiseTime", lambda v: f"{v:.3f}"),
            "overshoot": ("Overshoot", lambda v: f"{v:.1f}"),
            "settling_time": ("SettlingTime", lambda v: f"{v:.3f}"),
        }
        for key, (info_key, fmt) in measured_map.items():
            lbl = self.step_info_measured_lbl[key]
            if self.measured_step_info is None:
                lbl.setText("—")
                lbl.setStyleSheet("")
            else:
                measured = self.measured_step_info[info_key]
                lbl.setText(fmt(measured))
                color = thresholdColor(
                    measured, self.step_info[key], limit_is_minimum=False
                )
                lbl.setStyleSheet(f"color: {color}" if color else "")

    def setGainForm(self, form):
        """Make the gains of form editable and driven by the sliders."""
        self.gain_form = form
        for edit_form, edits in self.gain_edit.items():
            for edit in edits.values():
                edit.setReadOnly(edit_form != form)
                edit.setFrame(edit_form == form)
        for gain, slider in self.gain_slider.items():
            minimum, maximum, step = kGainSliderRanges[form][gain]
            slider.setInterval(step)
            slider.setMinimum(minimum)
            slider.setMaximum(maximum)
        self.updateKIDSliders()

    def gainsInForm(self, form, gains=None):
        """Gains of form in parameter units, as shown and edited, the current
        ones by default."""
        gains = scaledGains(self.gains if gains is None else gains, self.gain_scale)
        return gains if form == "ideal" else parallelGains(gains)

    def setGainScale(self, scale):
        self.gain_scale = scale
        self.lbl_gain_scale.setText(f"Parameter units: gain = value × {scale:g}")
        self.lbl_gain_scale.setVisible(scale != 1.0)
        self.updateKIDSliders()

    def setGainInActiveForm(self, gain, value):
        """Returns False when the gains have no ideal form (parallel Kp = 0)."""
        gains = self.gainsInForm(self.gain_form)
        gains[gain] = value
        ideal = idealGains(gains, self.gain_form)
        if ideal is None:
            return False
        self.gains = scaledGains(ideal, 1.0 / self.gain_scale)
        return True

    def updateGainFromSlider(self, gain: str):
        if self.gain_slider[gain].hasFocus():
            self.setGainInActiveForm(gain, self.gain_slider[gain].value())
            self.showGains()
            if self.gain_slider[gain].isSliderDown():
                self.updateClosedLoop()

    def updateGainFromEdit(self, form, gain):
        edit = self.gain_edit[form][gain]
        if form != self.gain_form or not edit.hasFocus() or not isNumber(edit.text()):
            return
        value = float(edit.text())
        if self.setGainInActiveForm(gain, value):
            self.gain_slider[gain].setValue(value)
            # Rewriting the edit being typed in would move its cursor
            self.showGains(skip=edit)
            self.updateClosedLoop()

    def showGains(self, skip=None):
        for form, edits in self.gain_edit.items():
            gains = self.gainsInForm(form)
            for gain, edit in edits.items():
                if edit is not skip:
                    edit.setText(kGainFormat[form].format(gains[gain]))
        self.updateReloadButton()

    def updateReloadButton(self):
        """Enabled while the gains or PID options differ from the flown ones."""
        options_changed = bool(self.flown_options) and (
            self.pid_no_zero_box.isChecked() != self.flown_options["p_on_feedback"]
            or self.negate_control_box.isChecked()
            != self.flown_options["negate_output"]
        )
        self.btn_reload_gains.setEnabled(
            self.flown_gains is not None
            and (self.gains != self.flown_gains or options_changed)
        )
        self.btn_reload_gains.setToolTip(kReloadGainsHint + self.gainCompressionNote())

    def createGmvcLayout(self):
        layout_gmvc = QFormLayout()

        layout_rise_time = QHBoxLayout()
        self.slider_rise_time = DoubleSlider(Qt.Horizontal)
        self.slider_rise_time.setMinimum(0.01)
        self.slider_rise_time.setMaximum(1.0)
        self.slider_rise_time.setInterval(0.01)
        self.slider_rise_time.setValue(self.rise_time)
        self.lbl_rise_time = QLabel("{:.2f}".format(self.rise_time))
        layout_rise_time.addWidget(self.slider_rise_time)
        layout_rise_time.addWidget(self.lbl_rise_time)
        self.slider_rise_time.valueChanged.connect(self.updateLabelRiseTime)
        layout_gmvc.addRow(QLabel("Rise time"), layout_rise_time)

        layout_damping = QHBoxLayout()
        self.slider_damping = DoubleSlider(Qt.Horizontal)
        self.slider_damping.setMinimum(0.0)
        self.slider_damping.setMaximum(2.0)
        self.slider_damping.setInterval(0.1)
        self.slider_damping.setValue(self.damping_index)
        self.lbl_damping = QLabel("{:.1f}".format(self.damping_index))
        layout_damping.addWidget(self.slider_damping)
        layout_damping.addWidget(self.lbl_damping)
        self.slider_damping.valueChanged.connect(self.updateLabelDamping)
        layout_gmvc.addRow(QLabel("Damping index"), layout_damping)

        layout_detune = QHBoxLayout()
        self.slider_detune = DoubleSlider(Qt.Horizontal)
        self.slider_detune.setMinimum(0.0)
        self.slider_detune.setMaximum(2.0)
        self.slider_detune.setInterval(0.1)
        self.slider_detune.setValue(self.detune_coeff)
        self.lbl_detune = QLabel("{:.1f}".format(self.detune_coeff))
        layout_detune.addWidget(self.slider_detune)
        layout_detune.addWidget(self.lbl_detune)
        self.slider_detune.valueChanged.connect(self.updateLabelDetune)
        layout_gmvc.addRow(QLabel("Detune coeff"), layout_detune)
        return layout_gmvc

    def updateLabelRiseTime(self):
        self.rise_time = self.slider_rise_time.value()
        self.lbl_rise_time.setText("{:.2f}".format(self.rise_time))
        if self.slider_rise_time.isSliderDown():
            self.computeController()

    def updateLabelDamping(self):
        self.damping_index = self.slider_damping.value()
        self.lbl_damping.setText("{:.1f}".format(self.damping_index))
        if self.slider_damping.isSliderDown():
            self.computeController()

    def updateLabelDetune(self):
        self.detune_coeff = self.slider_detune.value()
        self.lbl_detune.setText("{:.1f}".format(self.detune_coeff))
        if self.slider_detune.isSliderDown():
            self.computeController()

    def runIdentification(self):
        n_steps = len(self.t)

        n = self.sys_id_n_poles  # order of the denominator (a_1,...,a_n)
        m = self.sys_id_n_zeros  # order of the numerator (b_0,...,b_m)
        d = self.sys_id_delays  # number of delays
        id = SystemIdentification(n, m, d, self.dt)
        id.f_hp = self.f_hp_spinbox.value()
        id.f_lp = self.f_lp_spinbox.value()
        id.remove_offset = self.remove_offset_box.isChecked()

        est = id.fit(self.u, self.y, method=self.id_method_combo.currentText())

        self.btn_run_sys_id.setEnabled(False)
        self.setModel(id.getNum(), id.getDen())

    def setModel(self, num, den):
        """Show and analyse the plant model num / den, sampled at self.dt."""
        self.num = num
        self.den = den
        self.Gz = arx_transfer_function(self.num, self.den, self.dt)
        self.is_system_identified = True
        self.forgetChecks()
        self.updateTfDisplay(self.den[1:], self.num)
        self.plotPolesZeros()
        self.plotPlant()
        self.plotResiduals()
        self.replayInputData()

    def hasData(self):
        return len(self.t) > 0

    def predictionHorizon(self):
        return predictionHorizonSamples(self.horizon_spinbox.value(), self.dt)

    def validationData(self):
        if self.validation is not None:
            return self.validation
        return LoggedData(self.t, self.u, self.y, self.reference, self.flown_gains)

    def flownController(self):
        """Gains, reference and PID options flown over the validation data,
        None when the preset does not give them."""
        data = self.validationData()
        if data.reference is None or data.flown_gains is None:
            return None
        return {
            "gains": data.flown_gains,
            "reference": data.reference,
            "pid_options": self.flown_options,
        }

    def replayInputData(self):
        if not self.is_system_identified:
            return
        self.checkStability()
        data = self.validationData()
        if len(data.t) == 0:
            return
        d = self.sys_id_delays
        u_detrended = detrend(data.u)
        u_delayed = np.concatenate(
            ([0 for k in range(d)], u_detrended[0 : (len(u_detrended) - d)])
        )
        self.t_est, self.y_est = ctrl.forced_response(self.Gz, T=data.t, U=u_delayed)
        if len(self.t_est) > len(self.y_est):
            self.t_est = self.t_est[0 : len(self.y_est - 1)]

        self.updatePredictionFit()
        self.updateClosedLoopFit()

        self.plotInputOutput()

    def updatePredictionFit(self):
        data = self.validationData()
        if not self.is_system_identified or len(data.u) == 0:
            return
        fit = compute_prediction_fit(
            self.num,
            self.den,
            self.sys_id_delays,
            data.u,
            data.y,
            self.predictionHorizon(),
            self.remove_offset_box.isChecked(),
        )
        self.prediction_fit = fit
        showFit(self.lbl_fit, fit)
        self.updateModelCheck()

    def updateClosedLoopFit(self):
        flown_controller = self.flownController()
        data = self.validationData()
        if flown_controller is None:
            self.lbl_closed_loop_fit.setText("—")
            self.lbl_closed_loop_fit.setStyleSheet("")
            return
        fit = compute_closed_loop_fit(
            self.num,
            self.den,
            self.dt,
            self.sys_id_delays,
            flown_controller["gains"],
            data.t,
            flown_controller["reference"],
            data.y,
            **flown_controller["pid_options"],
        )
        if fit is None:
            self.lbl_closed_loop_fit.setText("unstable")
            self.lbl_closed_loop_fit.setStyleSheet("color: red")
        else:
            showFit(self.lbl_closed_loop_fit, fit)

    def checkStability(self):
        unstable = np.any(np.abs(self.Gz.poles()) > 1)
        if unstable:
            self.lbl_stability.setText("⚠ Unstable")
            self.lbl_stability.setStyleSheet("color: red")
            self.btn_stabilize.setVisible(True)
        else:
            self.lbl_stability.setText("✓ Stable")
            self.lbl_stability.setStyleSheet("color: green")
            self.btn_stabilize.setVisible(False)

    def stabilizeModel(self):
        poles = self.Gz.poles()
        stable_poles = np.where(np.abs(poles) > 1, 1.0 / np.conj(poles), poles)
        self.setModel(self.num, np.real(np.poly(stable_poles)))
        self.computeController()

    def updateTfDisplay(self, a_coeffs, b_coeffs):

        for i in range(self.sys_id_n_poles):
            self.t_coeffs.setItem(i, 0, QTableWidgetItem("{:.6f}".format(a_coeffs[i])))

        for i in range(self.sys_id_n_zeros + 1):
            self.t_coeffs.setItem(
                self.sys_id_n_poles + i,
                0,
                QTableWidgetItem("{:.6f}".format(b_coeffs[i])),
            )

        dt = self.Gz.dt
        self.line_edit_dt.setText("{:.4f}".format(dt))
        self.btn_update_model.setEnabled(False)

    def plotPolesZeros(self):
        if not self.is_system_identified:
            return
        poles = self.Gz.poles()
        zeros = self.Gz.zeros()
        self.pole_markers.setData(poles.real, poles.imag)
        self.zero_markers.setData(zeros.real, zeros.imag)

    def updateModel(self):
        self.btn_run_sys_id.setEnabled(True)

        self.den = [1.0]
        self.num = []

        for i in range(self.sys_id_n_poles):
            val = float(self.t_coeffs.item(i, 0).text())
            self.den.append(val)

        for i in range(self.sys_id_n_zeros + 1):
            val = float(self.t_coeffs.item(self.sys_id_n_poles + i, 0).text())
            self.num.append(val)

        dt = float(self.line_edit_dt.text())
        self.dt = dt
        if self.hasData():
            self.resampleData(dt)
        self.setModel(self.num, self.den)
        self.computeController()

    def isGmvcTabActive(self):
        return self.tuning_tabs.currentWidget() is self.tab_gmvc

    def computeController(self):
        if not self.is_system_identified:
            return

        if self.isGmvcTabActive():
            sigma = self.rise_time  # rise time
            delta = (
                self.damping_index
            )  # damping property, set between 0 and 2 (1 for Butterworth)
            lbda = self.detune_coeff
            (self.gains["P"], self.gains["I"], self.gains["D"]) = computePidGmvc(
                self.num, self.den, self.dt, sigma, delta, lbda, self.sys_id_delays
            )
            static_gain = sum(self.num) / sum(self.den)
            self.gains["FF"] = max(1 / static_gain, 0.0)
            if not self.pid_no_zero_box.isChecked():
                # GMVC designs P on the measurement: cancel the reference
                # path of P on the error
                self.gains["FF"] -= self.gains["P"]

        self.updateKIDSliders()
        self.updateClosedLoop()

    def updateKIDSliders(self):
        gains = self.gainsInForm(self.gain_form)
        # A slider with the focus would take the gain back from its position,
        # rounded to its step
        with signalsBlocked(*self.gain_slider.values()):
            for gain, slider in self.gain_slider.items():
                slider.setValue(gains[gain])
        self.showGains()

    def updateClosedLoop(self):
        if not self.is_system_identified:
            return
        loop = LoopModel(
            self.num,
            self.den,
            self.dt,
            self.sys_id_delays,
            self.gains,
            negate_output=self.negate_control_box.isChecked(),
            p_on_feedback=self.pid_no_zero_box.isChecked(),
        )

        t = np.arange(0, self.step_duration, self.dt)
        reference = np.ones_like(t)
        disturbance = np.where(
            t >= self.kDisturbanceTime, self.disturbance_amplitude, 0.0
        )
        self.plotClosedLoop(t, loop.simulate(t, reference, disturbance))
        self.plotFlownModelStepResponse(t, reference, disturbance)

        stability_margins = loop.stabilityMargins()
        is_stable = loop.isStable()
        self.plotBode(loop, stability_margins, is_stable)
        self.pending_robustness = (loop, stability_margins, is_stable)
        self.plotRobustness()

        self.tuning_check = checkTuning(
            loop,
            stability_margins,
            is_stable,
            MarginLimits(
                self.kMinGainMarginDb,
                self.kMinPhaseMarginDeg,
                self.kMinModulusMargin,
                self.kMinDelayMarginSamples,
            ),
        )
        self.checked_loop = (loop, stability_margins)
        self.updateModelCheck()

    def forgetChecks(self):
        """Until the loop of the next model is closed: nothing is checked."""
        self.checked_loop = None
        self.model_evidence = None
        self.tuning_check = None
        self.is_model_check_overridden = False
        self.showChecks(None)

    def updateModelCheck(self):
        """Check the model for the loop closed with the current gains."""
        model_check = None
        if (
            self.checked_loop is not None
            and self.prediction_fit is not None
            and self.hasData()
        ):
            if self.model_evidence is None:
                self.model_evidence = self.gatherModelEvidence()
            model_check = checkModel(
                *self.checked_loop, self.model_evidence, self.prediction_fit
            )
        self.showChecks(model_check)

    def gatherModelEvidence(self):
        """What the estimation data say about the model, whatever the gains."""
        flown_loop_is_stable = None
        if self.flown_gains is not None:
            flown_loop_is_stable = LoopModel(
                self.num,
                self.den,
                self.dt,
                self.sys_id_delays,
                self.flown_gains,
                **self.flown_options,
            ).isStable()
        return ModelEvidence(
            measured=measurePlant(self.u, self.y, self.dt, self.reference),
            num_samples=len(self.u),
            has_reference=self.reference is not None,
            feedback_correlation=feedbackCorrelation(
                self.num,
                self.den,
                self.sys_id_delays,
                *self.preprocessed(self.u, self.y),
                kResidualLags,
            ),
            flown_loop_is_stable=flown_loop_is_stable,
            has_validation=self.validation is not None,
        )

    def showChecks(self, model_check):
        """Show model_check and the tuning check of the current gains."""
        self.model_check = model_check
        self.model_check_badge.showCheck(model_check)
        self.checks_panel.showChecks(model_check, self.tuning_check)
        self.checks_corner.showChecks(
            model_check, self.tuning_check, self.is_model_check_overridden
        )
        self.strikeGains(
            model_check is not None
            and model_check.level == kBad
            and not self.is_model_check_overridden
        )

    def showBodeBand(self, center):
        """Shade the band around center, the frequencyOfInterest of the loop,
        on the Bode plot. None hides it."""
        band = bandAround(center, self.dt)
        for item in self.bode_bands:
            item.setVisible(band is not None)
            if band is not None:
                item.setRegion(np.log10(band))
        ps.setLegendEntry(
            self.bode_legend,
            self.bode_band_sample,
            None if center is None else f"Band around {center.name}",
        )

    def strikeGains(self, is_struck):
        """Gains of a bad model are shown struck through: they stay
        readable and editable, as changing them can clear the verdict."""
        if is_struck == self.are_gains_struck:
            return
        self.are_gains_struck = is_struck
        for edits in self.gain_edit.values():
            for edit in edits.values():
                font = edit.font()
                font.setStrikeOut(is_struck)
                edit.setFont(font)
                palette = QPalette()
                if is_struck:
                    palette.setColor(QPalette.Text, QColor(ps.MUTED))
                edit.setPalette(palette)

    def overrideModelCheck(self):
        self.is_model_check_overridden = True
        self.showChecks(self.model_check)

    def showChecksPanel(self, kind):
        """Show the details of the checks, at those of kind."""
        panel = self.checks_panel
        if not panel.was_placed:
            panel.was_placed = True
            # Left of the Bode plot, which its links point to
            plots = self.general_plots
            bode_left = plots.mapToGlobal(
                plots.mapFromScene(self.bode_mag_plot.sceneBoundingRect().topLeft())
            ).x()
            screen = self.screen().availableGeometry()
            panel.move(
                max(bode_left - panel.width() - kPanelGap, screen.left()),
                max(self.mapToGlobal(self.rect().topLeft()).y(), screen.top()),
            )
        panel.show()
        panel.raise_()
        panel.activateWindow()
        panel.showSection(kind)

    def showEvidence(self, plot):
        """Show what a check points to: the band the model is checked over on
        the Bode plot, the residuals or the margins of the robustness tab."""
        other_tabs = {
            "residuals": self.residual_plots,
            "robustness": self.robustness_plots,
        }
        if plot in other_tabs:
            self.plot_tabs.setCurrentWidget(other_tabs[plot])
            return
        self.plot_tabs.setCurrentWidget(self.general_plots)
        if self.model_check is not None and self.model_check.band is not None:
            self.zoomBodeOnBand(self.model_check.band)

    def zoomBodeOnBand(self, band):
        """Zoom the Bode plot on the band (Hz) and on the plant there, model
        and measured. A double click restores the default range."""
        f_low, f_high = band[0] / kBandZoomMargin, band[1] * kBandZoomMargin
        # The phase plot follows: its X axis is linked
        self.bode_mag_plot.getViewBox().setXRange(
            np.log10(f_low), np.log10(f_high), padding=0
        )
        for plot, curves in (
            (self.bode_mag_plot, self.bode_mag_curves),
            (self.bode_phase_plot, self.bode_phase_curves),
        ):
            shown = [
                curves[key].yData[
                    (curves[key].xData >= f_low) & (curves[key].xData <= f_high)
                ]
                for key in ("plant", "measured")
                if curves[key].xData is not None
            ]
            values = np.concatenate(shown) if shown else np.array([])
            values = values[np.isfinite(values)]
            if len(values) > 0:
                plot.getViewBox().setYRange(values.min(), values.max(), padding=0.15)

    def plotRobustness(self):
        """Robustness plots of the last loop, once their tab is shown: the root
        locus and the disk margins take most of the time of a gain change."""
        if (
            self.pending_robustness is None
            or self.plot_tabs.currentWidget() is not self.robustness_plots
        ):
            return
        loop, stability_margins, is_stable = self.pending_robustness
        self.pending_robustness = None
        self.plotNyquist(loop, stability_margins, is_stable)
        self.plotSensitivities(loop, is_stable)
        self.plotRootLocus(loop, stability_margins[0], is_stable)

    def plotClosedLoop(self, t, y):
        # Compute metrics on pre-disturbance portion only
        mask = t < self.kDisturbanceTime
        try:
            self.measured_step_info = ctrl.step_info(
                y[mask], timepts=t[mask], final_output=1.0
            )
        except (IndexError, ValueError):
            self.measured_step_info = None

        self.step_reference_curve.setData([t[0], t[0], t[-1]], [0, 1, 1])
        self.step_response_curve.setData(t, y)
        self.updateStepInfoEnvelope()

    def plotFlownStepResponse(self):
        """Response of the flown loop to a step of its reference, measured
        from the estimation range."""
        response = None
        if self.reference is not None:
            t, response, _ = compute_step_responses(self.reference, self.y, self.t)
        if response is None:
            t, response = [], []
        self.flown_step_response_curve.setData(t, response)
        self.updateStepLegend()

    def plotFlownModelStepResponse(self, t, reference, disturbance):
        """Response of the model closed with the gains flown in the estimation
        range, to the same step and disturbance as with the current gains.
        None when the log does not give these gains or when that loop is
        unstable."""
        inputs = (
            list(self.num),
            list(self.den),
            self.dt,
            self.sys_id_delays,
            self.flown_gains and dict(self.flown_gains),
            dict(self.flown_options),
            (self.step_duration, self.kDisturbanceTime, self.disturbance_amplitude),
        )
        # The gains being tuned do not change it
        if inputs == self.flown_model_step_inputs:
            return
        self.flown_model_step_inputs = inputs

        response = []
        if self.flown_gains is not None:
            loop = LoopModel(
                self.num,
                self.den,
                self.dt,
                self.sys_id_delays,
                self.flown_gains,
                **self.flown_options,
            )
            if loop.isStable():
                response = loop.simulate(t, reference, disturbance)
        self.flown_model_step_curve.setData(t[: len(response)], response)
        self.updateStepLegend()

    def updateStepLegend(self):
        """The responses with the flown gains are listed while they are
        shown, the model's first."""
        for curve, name in (
            (self.flown_model_step_curve, "Model, flown gains"),
            (self.flown_step_response_curve, "Measured, flown gains"),
        ):
            ps.setLegendEntry(self.step_legend, curve, None)
            if curve.xData is not None and len(curve.xData) > 0:
                ps.setLegendEntry(self.step_legend, curve, name)

    def plotBode(self, loop, stability_margins, is_stable):
        gain_margin, phase_margin, _, phase_crossover, gain_crossover, _ = (
            stability_margins
        )
        gain_margin_db = 20 * np.log10(gain_margin)
        margins = {
            "gain": (
                f"Gain margin: {gain_margin_db:.2f}dB (@{phase_crossover / (2 * np.pi):.1f}Hz)",
                thresholdColor(
                    gain_margin_db, self.kMinGainMarginDb, limit_is_minimum=True
                ),
            ),
            "phase": (
                f"Phase margin: {phase_margin:.1f}deg (@{gain_crossover / (2 * np.pi):.1f}Hz)",
                thresholdColor(
                    phase_margin, self.kMinPhaseMarginDeg, limit_is_minimum=True
                ),
            ),
        }
        if not is_stable:
            margins = {
                "gain": (self.kUnstableLoopText, ps.CRITICAL),
                "phase": ("", None),
            }

        w = np.geomspace(0.1, np.pi / self.dt, 500)
        mag_ol, phase_ol, _ = ctrl.frequency_response(loop.loop_gain, omega=w)
        # From the transfer functions: the state-space closed loop needs a
        # linear solve per frequency
        closed_loop = loop.sensitivities(w)["TF"]
        mag_cl, phase_cl = np.abs(closed_loop), np.angle(closed_loop)
        f = w / (2 * np.pi)

        self.bode_mag_curves["open"].setData(f, 20 * np.log10(mag_ol))
        self.bode_mag_curves["closed"].setData(f, 20 * np.log10(mag_cl))
        self.bode_phase_curves["open"].setData(f, np.rad2deg(phase_ol))
        self.bode_phase_curves["closed"].setData(f, np.rad2deg(phase_cl))
        self.bode_margin_text.setLines(margins.values())
        self.showBodeBand(frequencyOfInterest(stability_margins))

        f_range = (np.log10(f[0]), np.log10(f[-1]))
        self.bode_mag_plot.getViewBox().setDefaultRange(f_range, (-20, 20))
        self.bode_phase_plot.getViewBox().setDefaultRange(f_range, (-180, 180))

    def plotPlant(self):
        w = np.geomspace(0.1, np.pi / self.dt, 500)
        delay = np.exp(-1j * w * self.sys_id_delays * self.dt)
        mag, phase, _ = ctrl.frequency_response(self.Gz, omega=w)
        plant = mag * np.exp(1j * phase) * delay
        plant_phase = np.unwrap(np.angle(plant))
        self.bode_mag_curves["plant"].setData(w / (2 * np.pi), 20 * np.log10(mag))
        self.bode_phase_curves["plant"].setData(
            w / (2 * np.pi), np.rad2deg(plant_phase)
        )

        # Measured from the estimation range too: the response does not depend
        # on the model, so it shows what the model could not fit, and that
        # range is usually the best excited one. A validation range whose
        # response differs is a different plant, or poorly excited
        has_validation = self.validation is not None
        ps.setLegendEntry(
            self.bode_legend,
            self.bode_mag_curves["measured"],
            "Plant measured, estimation" if has_validation else "Plant measured",
        )
        ps.setLegendEntry(
            self.bode_legend,
            self.bode_mag_curves["measured_validation"],
            "Plant measured, validation" if has_validation else None,
        )
        self.plotMeasuredPlant(
            "measured",
            LoggedData(self.t, self.u, self.y, self.reference),
            w / (2 * np.pi),
            plant_phase,
        )
        self.plotMeasuredPlant(
            "measured_validation", self.validation, w / (2 * np.pi), plant_phase
        )

    def plotMeasuredPlant(self, key, data, model_f, model_phase):
        for points_key in (key, f"{key}_poor"):
            self.bode_mag_curves[points_key].setData([], [])
            self.bode_phase_curves[points_key].setData([], [])
        if data is None or len(data.u) < kMinCoherenceSamples:
            return
        f, measured, gamma2 = measured_frequency_response(
            data.u, data.y, self.dt, data.reference
        )
        # Put the measured phase on the branch of the model's to compare them
        model_phase = np.interp(f, model_f, model_phase)
        measured_phase = model_phase + np.angle(measured * np.exp(-1j * model_phase))
        is_good = gamma2 >= kMinGoodCoherence
        for points_key, points in ((key, is_good), (f"{key}_poor", ~is_good)):
            self.bode_mag_curves[points_key].setData(
                f[points], 20 * np.log10(np.abs(measured[points]))
            )
            self.bode_phase_curves[points_key].setData(
                f[points], np.rad2deg(measured_phase[points])
            )

    def plotNyquist(self, loop, stability_margins, is_stable):
        w = np.geomspace(1e-2, np.pi / self.dt, 2000)
        mag, phase, _ = ctrl.frequency_response(loop.loop_gain, omega=w)
        loop_response = mag * np.exp(1j * phase)
        self.nyquist_curve.setData(loop_response.real, loop_response.imag)
        self.nyquist_mirror_curve.setData(loop_response.real, -loop_response.imag)

        for item in self.nyquist_margin_items.values():
            item.setData([], [])
        if is_stable:
            margin_texts = self.annotateNyquistMargins(loop, stability_margins)
        else:
            margin_texts = [(self.kUnstableLoopText, ps.CRITICAL)]
        self.nyquist_margin_text.setLines(margin_texts)

    def plotSensitivities(self, loop, is_stable):
        omega = np.geomspace(0.1, loop.nyquistFrequency(), 500)
        f = omega / (2 * np.pi)
        magnitudes_db = {
            key: 20 * np.log10(np.abs(response))
            for key, response in loop.sensitivities(omega).items()
        }
        for key, curve in self.sensitivity_curves.items():
            curve.setData(f, magnitudes_db[key])

        max_sensitivity_db = -20 * np.log10(self.kMinModulusMargin)
        self.max_sensitivity_curve.setData(
            [f[0], f[-1]], [max_sensitivity_db, max_sensitivity_db]
        )

        if is_stable:
            i_peak = np.argmax(magnitudes_db["S"])
            peak_db = magnitudes_db["S"][i_peak]
            color = thresholdColor(peak_db, max_sensitivity_db, limit_is_minimum=False)
            self.sensitivity_peak_marker.setData(
                [f[i_peak]], [peak_db], symbolBrush=color or ps.INK
            )
            self.sensitivity_text.setLines(
                [(f"Peak sensitivity: {peak_db:.2f}dB (@{f[i_peak]:.1f}Hz)", color)]
            )
        else:
            self.sensitivity_peak_marker.setData([], [])
            self.sensitivity_text.setLines([(self.kUnstableLoopText, ps.CRITICAL)])

        all_db = np.concatenate(list(magnitudes_db.values()))
        highest_db = np.max(all_db[np.isfinite(all_db)], initial=-np.inf)
        self.sensitivity_plot.getViewBox().setDefaultRange(
            (np.log10(f[0]), np.log10(f[-1])), (-60, max(20, highest_db + 5))
        )

    def updateZPlaneGrid(self, f_nyquist):
        if f_nyquist == self.z_grid_f_nyquist:
            return
        self.z_grid_f_nyquist = f_nyquist
        x, y, labels = zPlaneGrid(f_nyquist)
        self.z_grid_curve.setData(x, y)

        for label in self.z_grid_labels:
            self.root_locus_plot.removeItem(label)
        font = QFont()
        font.setPointSize(6)
        self.z_grid_labels = []
        for label_x, label_y, text in labels:
            label = pg.TextItem(text, color=ps.MUTED, anchor=(0, 1))
            label.setFont(font)
            label.setPos(label_x, label_y)
            self.root_locus_plot.addItem(label, ignoreBounds=True)
            self.z_grid_labels.append(label)

    def plotRootLocus(self, loop, gain_margin, is_stable):
        self.updateZPlaneGrid(loop.nyquistFrequency() / (2 * np.pi))
        legend = self.root_locus_legend

        kp = self.gains["P"]
        if kp == 0:
            for item in self.rootLocusMarkers():
                item.setData([], [])
                ps.setLegendEntry(legend, item, None)
            self.root_locus_text.setLines([("Kp = 0: the loop is open", None)])
            return
        self.root_locus_text.setLines([])

        max_gain_scale = 10.0
        if is_stable and np.isfinite(gain_margin):
            max_gain_scale = max(max_gain_scale, 2 * gain_margin)
        gain_scales = np.concatenate(([0.0], np.geomspace(1e-3, max_gain_scale, 1000)))
        loci = loop.rootLocus(gain_scales)
        branches = nanSeparated(loci)
        self.loci_curve.setData(branches.real, branches.imag)

        self.open_loop_pole_markers.setData(loci[0].real, loci[0].imag)
        ps.setLegendEntry(legend, self.open_loop_pole_markers, "Open-loop poles")
        zeros = ctrl.zeros(loop.loop_gain)
        self.open_loop_zero_markers.setData(zeros.real, zeros.imag)
        ps.setLegendEntry(legend, self.open_loop_zero_markers, "Open-loop zeros")

        poles = loop.closedLoopPoles()
        self.closed_loop_pole_markers.setData(
            poles.real,
            poles.imag,
            symbolBrush=ps.GOOD if is_stable else ps.CRITICAL,
        )
        ps.setLegendEntry(legend, self.closed_loop_pole_markers, f"Kp = {kp:.3g}")

        limit_markers = self.stability_limit_pole_markers
        if is_stable and np.isfinite(gain_margin):
            poles = loop.closedLoopPoles(gain_margin)
            limit_markers.setData(poles.real, poles.imag)
            ps.setLegendEntry(
                legend,
                limit_markers,
                f"Kp = {gain_margin * kp:.3g} (stability limit)",
            )
        else:
            limit_markers.setData([], [])
            ps.setLegendEntry(legend, limit_markers, None)

    def annotateNyquistMargins(self, loop, stability_margins):
        open_loop = loop.loop_gain
        (
            gain_margin,
            phase_margin,
            modulus_margin,
            phase_crossover,
            gain_crossover,
            modulus_margin_w,
        ) = stability_margins
        w_nyquist = np.pi / self.dt
        unit_circle = np.exp(1j * np.linspace(0, 2 * np.pi, 200))
        items = self.nyquist_margin_items

        margin_texts = []

        if np.isfinite(gain_margin) and gain_margin > 0:
            gain_margin_db = 20 * np.log10(gain_margin)
            color = thresholdColor(
                gain_margin_db, self.kMinGainMarginDb, limit_is_minimum=True
            )
            showMarginLine(items["gain_line"], [-1, -1 / gain_margin], [0, 0], color)
            showMarginPoint(items["gain_point"], -1 / gain_margin, 0, color)
            margin_texts.append(
                (
                    f"Gain margin: {gain_margin_db:.2f}dB (@{phase_crossover / (2 * np.pi):.1f}Hz)",
                    color,
                )
            )

        if np.isfinite(phase_margin):
            color = thresholdColor(
                phase_margin, self.kMinPhaseMarginDeg, limit_is_minimum=True
            )
            # Arc from the critical point to the gain crossover on the unit circle
            arc_angle = np.linspace(np.pi, np.pi + np.deg2rad(phase_margin), 50)
            showMarginLine(
                items["phase_arc"], np.cos(arc_angle), np.sin(arc_angle), color
            )
            crossover_point = np.exp(1j * arc_angle[-1])
            showMarginPoint(
                items["phase_point"], crossover_point.real, crossover_point.imag, color
            )
            margin_texts.append(
                (
                    f"Phase margin: {phase_margin:.1f}deg (@{gain_crossover / (2 * np.pi):.1f}Hz)",
                    color,
                )
            )

        if np.isfinite(modulus_margin):
            color = thresholdColor(
                modulus_margin, self.kMinModulusMargin, limit_is_minimum=True
            )
            modulus_circle = -1 + modulus_margin * unit_circle
            showMarginLine(
                items["modulus_circle"],
                modulus_circle.real,
                modulus_circle.imag,
                color,
                style="--",
                width=1.0,
            )
            closest_point = complex(
                ctrl.evalfr(
                    open_loop, np.exp(1j * min(modulus_margin_w, w_nyquist) * self.dt)
                )
            )
            showMarginLine(
                items["modulus_line"],
                [-1, closest_point.real],
                [0, closest_point.imag],
                color,
            )
            showMarginPoint(
                items["modulus_point"], closest_point.real, closest_point.imag, color
            )
            margin_texts.append(
                (
                    f"Modulus margin: {modulus_margin:.2f} (@{modulus_margin_w / (2 * np.pi):.1f}Hz)",
                    color,
                )
            )

        delay_margin, delay_crossover = loop.delayMargin()
        if np.isfinite(delay_margin):
            delay_margin_samples = delay_margin / self.dt
            margin_texts.append(
                (
                    f"Delay margin: {delay_margin * 1e3:.1f}ms = {delay_margin_samples:.1f} samples (@{delay_crossover / (2 * np.pi):.1f}Hz)",
                    thresholdColor(
                        delay_margin_samples,
                        self.kMinDelayMarginSamples,
                        limit_is_minimum=True,
                    ),
                )
            )

        alpha, disk_gain_margin_db, disk_phase_margin_deg, disk_omega = (
            loop.diskMargins()
        )
        if alpha < 2:
            # The loop tolerates any gain f in the disk D(alpha) when L avoids
            # -1/f: a disk crossing the real axis at -a and -1/a
            a = (1 - alpha / 2) / (1 + alpha / 2)
            disk = -(a + 1 / a) / 2 + (1 / a - a) / 2 * unit_circle
            showMarginLine(
                items["disk"], disk.real, disk.imag, ps.VIOLET, style=":", width=1.2
            )
            margin_texts.append(
                (
                    f"Disk margin: ±{disk_gain_margin_db:.2f}dB, ±{disk_phase_margin_deg:.1f}deg (@{disk_omega / (2 * np.pi):.1f}Hz)",
                    ps.VIOLET,
                )
            )

        return margin_texts

    def scaledInput(self, input, true_airspeed):
        if len(true_airspeed) != len(input):
            return input
        scale_type = self.input_scale_choices[self.input_scale_combo.currentIndex()]
        if scale_type == "True airspeed":
            return input * np.array(true_airspeed) / self.trim_airspeed
        if scale_type == "True airspeed^2":
            return input * (np.array(true_airspeed) / self.trim_airspeed) ** 2
        return input

    def plotInputOutput(self, redraw=False):
        has_airspeed = self.hasData() and len(self.true_airspeed) == len(self.input)
        if has_airspeed:
            self.u = self.scaledInput(self.input, self.true_airspeed)
            if self.validation is not None:
                self.validation.u = self.scaledInput(
                    self.validation.input, self.validation.true_airspeed
                )
        self.input_scale_combo.setEnabled(has_airspeed)
        self.line_edit_trim.setEnabled(has_airspeed)

        # The model curve is the simulation on the validation data
        data = self.validationData()
        ps.stylePlot(
            self.io_plot,
            title="Logged data" if self.validation is None else "Validation data",
        )
        self.input_curve.setData(data.t, data.u)
        self.output_curve.setData(data.t, data.y)
        if self.is_system_identified and len(data.t) > 0:
            try:
                offset = float(self.line_edit_offset.text())
            except ValueError:
                offset = 0
            self.model_curve.setData(self.t_est, self.y_est + offset)
        if redraw:
            self.io_plot.getViewBox().resetRange()

    def loadLog(self):
        select = DataSelectionWindow(self.file_name, self.data_selection)

        if select.file_name and select.exec_():
            self.applyDataSelection(select)
            self.runIdentification()
            self.computeController()

    def applyDataSelection(self, select, offer_flown_gains=True):
        """Load the data selected in a DataSelectionWindow, not identified yet.

        Gains tuned on the previous data are kept, unless offer_flown_gains
        and the user prefers the gains flown in these data.
        """
        self.reset()
        self.file_name = select.file_name
        self.parameters_window.showParameters(
            select.data_extractor.getParameterGroups(),
            os.path.basename(self.file_name),
        )
        self.data_selection = select.currentSelection()
        self.t = select.t - select.t[0]
        self.input = select.u
        self.u = self.input
        self.y = select.y
        self.true_airspeed = select.v
        self.reference = select.r
        self.flown_gains = select.flown_gains
        self.flown_gain_compression = select.flown_gain_compression
        self.validation = None
        if select.validation is not None:
            self.validation = LoggedData(
                t=select.validation.t - select.validation.t[0],
                u=select.validation.u,
                y=select.validation.y,
                reference=select.validation.r,
                flown_gains=select.validation.flown_gains,
                input=select.validation.u,
                true_airspeed=select.validation.v,
            )
        self.flown_gain_form = select.flown_gain_form
        self.setGainScale(select.flown_gain_scale or 1.0)
        self.flown_options = select.flown_options or {}
        if self.gains == self.untuned_gains or (
            offer_flown_gains
            and self.flown_gains is not None
            and self.confirmFlownGains()
        ):
            self.loadFlownController()
        if self.flown_gain_form is not None:
            self.gain_form_radio[self.flown_gain_form].setChecked(True)
        self.updateReloadButton()
        trim_airspeed = select.getTrimAirspeed()

        if trim_airspeed is not None:
            self.line_edit_trim.setValue(trim_airspeed)

        self.refreshInputOutputData()
        self.btn_find_params.setEnabled(True)

    def loadFlownController(self):
        """Gains and PID options flown in the log, the minimum gains when the
        preset does not give them."""
        if "p_on_feedback" in self.flown_options:
            self.pid_no_zero_box.setChecked(self.flown_options["p_on_feedback"])
            self.negate_control_box.setChecked(self.flown_options["negate_output"])
        if self.flown_gains is not None:
            self.gains = dict(self.flown_gains)
        else:
            self.gains = scaledGains(kMinimumGains, 1.0 / self.gain_scale)
        self.untuned_gains = dict(self.gains)
        self.updateKIDSliders()

    def confirmFlownGains(self):
        form = self.flown_gain_form or "parallel"
        flown_gains = ", ".join(
            f"{gainLabel(gain)} {value:.4g}"
            for gain, value in self.gainsInForm(form, self.flown_gains).items()
        )
        answer = QMessageBox.question(
            self,
            "Select data",
            "Replace the current tuning with the gains flown in this log?\n\n"
            f"Flown gains ({form}): {flown_gains}{self.gainCompressionNote()}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def gainCompressionNote(self):
        if self.flown_gain_compression == 1.0:
            return ""
        return (
            f" (the parameters times {self.flown_gain_compression:.2f}, their "
            "mean gain compression over the estimation range)"
        )

    def reloadFlownController(self):
        with signalsBlocked(self.pid_no_zero_box, self.negate_control_box):
            self.loadFlownController()
        self.updateClosedLoop()

    def refreshInputOutputData(self):
        self.reset()
        if self.file_name:
            dt = max(get_delta_mean(self.t), 0.008)
            self.resampleData(dt)
            self.plotInputOutput(redraw=True)
            self.plotFlownStepResponse()

    def resampleData(self, dt):
        self.dt = dt
        t_new = np.arange(0, self.t[-1] + self.dt, self.dt)
        self.u = resample_interp(self.t, self.u, t_new)
        self.y = resample_interp(self.t, self.y, t_new)
        self.input = resample_interp(self.t, self.input, t_new)
        if self.reference is not None:
            self.reference = resample_interp(self.t, self.reference, t_new)

        if len(self.true_airspeed) > 0:
            self.true_airspeed = resample_interp(self.t, self.true_airspeed, t_new)

        self.t = t_new
        if self.validation is not None:
            self.validation = self.validation.resampled(dt)

    def sessionState(self):
        """State of each session group, None for a group with nothing to save."""
        return {
            "data": self.dataState(),
            "preprocessing": self.preprocessingState(),
            "model_structure": self.modelStructureState(),
            "model": self.modelState(),
            "tuning": self.tuningState(),
            "others": self.othersState(),
        }

    def dataState(self):
        if self.data_selection is None:
            return None
        return {"log": os.path.abspath(self.file_name), **self.data_selection}

    def preprocessingState(self):
        return {
            "remove_offset": self.remove_offset_box.isChecked(),
            "hp_cutoff": self.f_hp_spinbox.value(),
            "lp_cutoff": self.f_lp_spinbox.value(),
            "input_scaling": self.input_scale_combo.currentText(),
            "trim_airspeed": self.line_edit_trim.value(),
        }

    def modelStructureState(self):
        return {
            "poles": self.line_edit_poles.value(),
            "zeros": self.line_edit_zeros.value(),
            "delays": self.line_edit_delays.value(),
            "method": self.id_method_combo.currentText(),
            "prediction_horizon": self.horizon_spinbox.value(),
        }

    def modelState(self):
        if not self.is_system_identified:
            return None
        return {
            "dt": float(self.dt),
            "delays": self.sys_id_delays,
            "num": [float(b) for b in self.num],
            "den": [float(a) for a in self.den],
        }

    def tuningState(self):
        return {
            "controller_tab": "GMVC" if self.isGmvcTabActive() else "PID",
            "gain_form": self.gain_form,
            "gains": {gain: float(value) for gain, value in self.gains.items()},
            "pi_no_zero": self.pid_no_zero_box.isChecked(),
            "negate_output": self.negate_control_box.isChecked(),
            "gmvc": {
                "rise_time": float(self.rise_time),
                "damping_index": float(self.damping_index),
                "detune": float(self.detune_coeff),
            },
        }

    def othersState(self):
        return {
            "step_info_max": {
                key: spinbox.value() for key, spinbox in self.step_info_spinbox.items()
            },
            "step_simulation": {
                key: spinbox.value() for key, spinbox in self.step_sim_spinbox.items()
            },
            "model_output_offset": self.line_edit_offset.value(),
        }

    def applySession(self, session, groups):
        """Load the groups of a sessionState(), data["log"] being the path of
        the log.

        The groups are applied in the order of the workflow, each on the
        result of the previous ones. Returns the groups loaded.
        """
        current = self.sessionState()
        states = {
            group: withDefaults(session[group], current[group])
            for group in kSessionGroups
            if group in groups and session.get(group) is not None
        }
        self.cancelParameterSearch()

        # A loaded tuning replaces the flown gains anyway
        offer_flown_gains = "tuning" not in states
        if "data" in states and not self.applyDataState(
            states["data"], offer_flown_gains
        ):
            del states["data"]
        if "preprocessing" in states:
            self.applyPreprocessingState(states["preprocessing"])
        if "model_structure" in states:
            self.applyModelStructureState(states["model_structure"])
        if "model" in states:
            self.applyModelState(states["model"])
        elif "data" in states:
            self.runIdentification()
        if "tuning" in states:
            self.applyTuningState(states["tuning"])
        elif "data" in states or "model" in states:
            self.computeController()
        if "others" in states:
            self.applyOthersState(states["others"])

        identification_settings = {"data", "preprocessing", "model_structure", "model"}
        loaded_settings = identification_settings & states.keys()
        if loaded_settings and not ("data" in states and "model" not in states):
            # A model is up to date only with the settings it was fitted with
            self.btn_run_sys_id.setEnabled(
                self.hasData() and loaded_settings != identification_settings
            )
        return list(states)

    def cancelParameterSearch(self):
        if not hasattr(self, "_param_search_worker"):
            return
        worker = self._param_search_worker
        # Its result, even one already queued, would replace the model orders
        # being loaded
        worker.progress.disconnect(self.onParamSearchProgress)
        worker.finished.disconnect(self.onParamSearchFinished)
        worker._cancel = True
        worker.wait()
        del self._param_search_worker
        self.btn_find_params.setText("Find parameters")

    def applyDataState(self, state, offer_flown_gains):
        """Returns False when the selection could not be loaded."""
        select = DataSelectionWindow(state["log"], state)
        select.loadSelection()
        if select.result() != QDialog.Accepted:
            return False
        self.applyDataSelection(select, offer_flown_gains)
        return True

    def applyPreprocessingState(self, state):
        with signalsBlocked(
            self.remove_offset_box,
            self.f_hp_spinbox,
            self.f_lp_spinbox,
            self.input_scale_combo,
            self.line_edit_trim,
        ):
            self.remove_offset_box.setChecked(state["remove_offset"])
            self.f_hp_spinbox.setValue(state["hp_cutoff"])
            self.f_lp_spinbox.setValue(state["lp_cutoff"])
            index = self.input_scale_combo.findText(state["input_scaling"])
            if index > -1:
                self.input_scale_combo.setCurrentIndex(index)
            self.line_edit_trim.setValue(state["trim_airspeed"])
        self.trim_airspeed = self.line_edit_trim.value()
        if self.hasData():
            self.plotInputOutput()

    def applyModelStructureState(self, state):
        self.setModelOrders(state["poles"], state["zeros"], state["delays"])
        index = self.id_method_combo.findText(state["method"])
        if index > -1:
            with signalsBlocked(self.id_method_combo):
                self.id_method_combo.setCurrentIndex(index)
        self.horizon_spinbox.setValue(state["prediction_horizon"])

    def setModelOrders(self, n_poles, n_zeros, delays):
        with signalsBlocked(
            self.line_edit_poles, self.line_edit_zeros, self.line_edit_delays
        ):
            self.line_edit_poles.setValue(n_poles)
            self.line_edit_zeros.setValue(n_zeros)
            self.line_edit_delays.setValue(delays)
        self.sys_id_n_poles = n_poles
        self.sys_id_n_zeros = n_zeros
        self.updateCoeffTable()

    def applyModelState(self, state):
        num = [float(b) for b in state["num"]]
        den = [float(a) for a in state["den"]]
        self.setModelOrders(len(den) - 1, len(num) - 1, state["delays"])
        self.sys_id_delays = state["delays"]
        if not self.hasData():
            self.dt = state["dt"]
        elif state["dt"] != self.dt:
            self.resampleData(state["dt"])
        self.setModel(num, den)

    def applyTuningState(self, state):
        gmvc = state["gmvc"]
        self.slider_rise_time.setValue(gmvc["rise_time"])
        self.slider_damping.setValue(gmvc["damping_index"])
        self.slider_detune.setValue(gmvc["detune"])
        # As saved rather than as the slider steps round them
        self.rise_time = gmvc["rise_time"]
        self.damping_index = gmvc["damping_index"]
        self.detune_coeff = gmvc["detune"]
        self.tuning_tabs.setCurrentWidget(
            self.tab_gmvc if state["controller_tab"] == "GMVC" else self.tab_pid
        )
        with signalsBlocked(self.pid_no_zero_box, self.negate_control_box):
            self.pid_no_zero_box.setChecked(state["pi_no_zero"])
            self.negate_control_box.setChecked(state["negate_output"])
        if state["gain_form"] in self.gain_form_radio:
            self.gain_form_radio[state["gain_form"]].setChecked(True)
        # Not redesigned by the GMVC: the saved gains are the controller
        self.gains = {gain: float(value) for gain, value in state["gains"].items()}
        self.updateKIDSliders()
        self.updateClosedLoop()

    def applyOthersState(self, state):
        spinboxes = (
            *self.step_info_spinbox.values(),
            *self.step_sim_spinbox.values(),
            self.line_edit_offset,
        )
        with signalsBlocked(*spinboxes):
            for key, spinbox in self.step_info_spinbox.items():
                spinbox.setValue(state["step_info_max"][key])
            for key, spinbox in self.step_sim_spinbox.items():
                spinbox.setValue(state["step_simulation"][key])
            self.line_edit_offset.setValue(state["model_output_offset"])
        self.onStepInfoChanged()
        self.onStepSimChanged()
        if self.hasData():
            self.plotInputOutput()

    def saveSessionFile(self):
        states = self.sessionState()
        dialog = SessionGroupsDialog(
            self, "Save session", states, missing_text="Nothing to save yet"
        )
        if not dialog.exec_():
            return
        default_path = "autotune_session.yaml"
        if self.file_name:
            default_path = os.path.splitext(self.file_name)[0] + "_session.yaml"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save session",
            default_path,
            kSessionFileFilter,
            options=QFileDialog.DontUseNativeDialog,
        )
        if not path:
            return
        if not path.endswith((".yaml", ".yml")):
            path += ".yaml"
        try:
            saveSession(
                path, {group: states[group] for group in dialog.selectedGroups()}
            )
        except OSError as e:
            QMessageBox.critical(self, "Save session", f"Cannot write {path}: {e}")

    def loadSessionFile(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load session",
            os.path.dirname(self.file_name or ""),
            kSessionFileFilter,
            options=QFileDialog.DontUseNativeDialog,
        )
        if not path:
            return
        try:
            session = loadSession(path)
        except SessionError as e:
            QMessageBox.critical(self, "Load session", str(e))
            return
        dialog = SessionGroupsDialog(
            self,
            "Load session",
            {group: session.get(group) for group in kSessionGroups},
            missing_text="Not in this session",
            notes=kSessionLoadNotes,
        )
        if not dialog.exec_():
            return
        self.loadSessionGroups(path, session, dialog.selectedGroups())

    def loadSessionGroups(self, path, session, groups):
        if "data" in groups:
            log_path = self.locateSessionLog(path, session["data"].get("log", {}))
            if log_path is None:
                groups.remove("data")
            else:
                session["data"]["log"] = log_path
        self.applySession(session, groups)

    def locateSessionLog(self, session_path, log_entry):
        """Path of the log of the session, None to load it without its data."""
        log_path = resolveLogPath(session_path, log_entry)
        if log_path is None:
            name = os.path.basename(log_entry.get("path", ""))
            answer = QMessageBox.question(
                self,
                "Load session",
                f"The log {name} of the session is not found. Locate it? "
                "Otherwise the session loads without its data.",
            )
            if answer != QMessageBox.Yes:
                return None
            log_path, _ = QFileDialog.getOpenFileName(
                self,
                f"Locate {name}",
                os.path.dirname(session_path),
                "ULog (*.ulg)",
                options=QFileDialog.DontUseNativeDialog,
            )
            if not log_path:
                return None
        if not isSameLog(log_path, log_entry):
            answer = QMessageBox.question(
                self,
                "Load session",
                f"{log_path} differs from the log the session was saved with: "
                "its ranges may not select the same maneuver. Load it anyway?",
            )
            if answer != QMessageBox.Yes:
                return None
        return log_path

    def restartWithSession(self):
        """Restarts into the upgraded version, which restores the session."""
        states = {
            group: state
            for group, state in self.sessionState().items()
            if state is not None
        }
        fd, path = tempfile.mkstemp(prefix="autotune_restart_", suffix=".yaml")
        os.close(fd)
        try:
            saveSession(path, states)
        except OSError as e:
            QMessageBox.critical(
                self, "Restart", f"Cannot save the session to {path}: {e}"
            )
            return
        restart("--restore-session", path)

    def restoreSession(self, path):
        """Loads every group of a session saved by restartWithSession(), then
        deletes it."""
        try:
            session = loadSession(path)
        except SessionError as e:
            QMessageBox.critical(self, "Restore session", str(e))
            return
        groups = [group for group in kSessionGroups if session.get(group) is not None]
        self.loadSessionGroups(path, session, groups)
        os.remove(path)


class DoubleSlider(QSlider):

    def __init__(self, *args, **kargs):
        super(DoubleSlider, self).__init__(*args, **kargs)
        self._min = 0
        self._max = 99
        self.interval = 1

    def setValue(self, value):
        index = round((value - self._min) / self.interval)
        return super(DoubleSlider, self).setValue(int(index))

    def value(self):
        return self.index * self.interval + self._min

    @property
    def index(self):
        return super(DoubleSlider, self).value()

    def setIndex(self, index):
        return super(DoubleSlider, self).setValue(index)

    def setMinimum(self, value):
        self._min = value
        self._range_adjusted()

    def setMaximum(self, value):
        self._max = value
        self._range_adjusted()

    def setInterval(self, value):
        # To avoid division by zero
        if not value:
            raise ValueError("Interval of zero specified")
        self.interval = value
        self._range_adjusted()

    def _range_adjusted(self):
        number_of_steps = int((self._max - self._min) / self.interval)
        super(DoubleSlider, self).setMaximum(number_of_steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="System identification and controller tuning tool for PX4"
    )
    parser.add_argument(
        "--restore-session",
        metavar="PATH",
        help="load every group of a session, then delete it (after an upgrade)",
    )
    args, qt_args = parser.parse_known_args()
    # A restart reuses sys.argv: it must not restore this session again
    sys.argv[1:] = qt_args
    app = QApplication(sys.argv)

    main = Window()
    main.show()
    if args.restore_session:
        main.restoreSession(args.restore_session)
    main.update_banner.startCheck()

    sys.exit(app.exec_())
