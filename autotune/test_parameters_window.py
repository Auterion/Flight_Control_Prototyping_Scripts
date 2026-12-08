"""Functional tests of the window listing the parameters of the log.

Run with:  QT_QPA_PLATFORM=offscreen poetry run pytest test_parameters_window.py
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import presets  # noqa: E402
import pytest  # noqa: E402
from data_selection_window import DataSelectionWindow  # noqa: E402
from log_parameters import LogParameter, ParameterGroup  # noqa: E402
from parameters_window import ParametersWindow  # noqa: E402
from PyQt5.QtCore import QEvent, QObject, Qt  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

import autotune  # noqa: E402

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
X500_LOG = os.path.join(LOGS, "quadrotor_x500.ulg")
VTOL_LOG = os.path.join(LOGS, "vtol_standard.ulg")

GROUPS = [
    ParameterGroup(
        "PX4",
        (
            LogParameter("MC_PITCHRATE_P", "0.12", description="Pitch rate P gain"),
            LogParameter(
                "MC_ROLLRATE_P",
                "0.15",
                unit="rad/s",
                description="Roll rate P gain",
                long_description="Roll rate <proportional> gain.\nIdeal form.",
            ),
            LogParameter("SDLOG_MODE", "1 (from boot until disarm)"),
        ),
    ),
    ParameterGroup(
        "com.example.camera",
        (LogParameter("CAM_FPS", "25", unit="Hz", description="Frame rate"),),
    ),
]


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def parameters(qapp):
    window = ParametersWindow()
    window.showParameters(GROUPS, "flight.ulg")
    window.show()
    return window


def group_items(window):
    tree = window.tree
    return [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]


def shown_groups(window):
    return [item.text(0) for item in group_items(window) if not item.isHidden()]


def shown_parameters(window):
    return [
        group_item.child(i).text(0)
        for group_item in group_items(window)
        for i in range(group_item.childCount())
        if not group_item.child(i).isHidden()
    ]


def test_parameters_are_listed_in_a_collapsed_group_per_app(parameters):
    assert parameters.windowTitle() == "Parameters — flight.ulg"
    assert parameters.show_action.isEnabled()
    assert shown_groups(parameters) == ["PX4  (3)", "com.example.camera  (1)"]
    assert not any(item.isExpanded() for item in group_items(parameters))
    assert shown_parameters(parameters) == [
        "MC_PITCHRATE_P",
        "MC_ROLLRATE_P",
        "SDLOG_MODE",
        "CAM_FPS",
    ]


def test_parameter_row_shows_value_unit_and_description(parameters):
    roll_rate_p = group_items(parameters)[0].child(1)

    assert [roll_rate_p.text(column) for column in range(4)] == [
        "MC_ROLLRATE_P",
        "0.15",
        "rad/s",
        "Roll rate P gain",
    ]
    assert roll_rate_p.toolTip(0) == (
        "<qt><p>MC_ROLLRATE_P = 0.15 rad/s</p><p>Roll rate P gain</p>"
        "<p>Roll rate &lt;proportional&gt; gain.<br>Ideal form.</p>"
    )


def test_search_keeps_the_found_parameters_and_their_groups(parameters):
    parameters.search.setText("ratep")

    assert shown_parameters(parameters) == ["MC_PITCHRATE_P", "MC_ROLLRATE_P"]
    assert shown_groups(parameters) == ["PX4  (2 of 3)"]


def test_search_finds_in_the_description(parameters):
    parameters.search.setText("frame")

    assert shown_parameters(parameters) == ["CAM_FPS"]
    assert shown_groups(parameters) == ["com.example.camera  (1 of 1)"]


def test_search_without_result_hides_every_group(parameters):
    parameters.search.setText("nothing like this")

    assert shown_parameters(parameters) == []
    assert shown_groups(parameters) == []


def test_search_expands_the_groups_until_it_is_cleared(parameters):
    px4, camera = group_items(parameters)
    camera.setExpanded(True)

    parameters.search.setText("rate")
    assert px4.isExpanded() and camera.isExpanded()

    parameters.search.clear()
    assert not px4.isExpanded()
    assert camera.isExpanded()
    assert shown_groups(parameters) == ["PX4  (3)", "com.example.camera  (1)"]
    assert len(shown_parameters(parameters)) == 4


def test_group_found_later_in_the_search_is_expanded(parameters):
    px4, _ = group_items(parameters)
    parameters.search.setText("fps")
    assert px4.isHidden()

    parameters.search.setText("rate")

    assert not px4.isHidden()
    assert px4.isExpanded()


def test_group_collapsed_while_searching_stays_collapsed(parameters):
    px4, camera = group_items(parameters)
    parameters.search.setText("r")
    px4.setExpanded(False)

    parameters.search.setText("ra")

    assert not px4.isExpanded()
    assert camera.isExpanded()


def test_search_applies_to_the_parameters_of_another_log(parameters):
    parameters.search.setText("fps")

    parameters.showParameters(GROUPS[:1], "other.ulg")

    assert parameters.windowTitle() == "Parameters — other.ulg"
    assert shown_parameters(parameters) == []

    parameters.showParameters(GROUPS, "flight.ulg")

    assert shown_parameters(parameters) == ["CAM_FPS"]
    assert all(item.isExpanded() for item in group_items(parameters))


def test_search_field_has_the_focus_when_the_window_is_shown(qapp, parameters):
    parameters.activateWindow()
    qapp.processEvents()

    assert parameters.search.hasFocus()


@pytest.fixture
def temporary_presets(tmp_path, monkeypatch):
    monkeypatch.setattr(
        presets, "presets_file_path", lambda: str(tmp_path / "presets.yaml")
    )


def load_log(window, log, monkeypatch):
    selection = DataSelectionWindow(log)
    selection.combo_preset.setCurrentIndex(selection.combo_preset.findText("Rollrate"))
    selection.exec_ = lambda: selection.loadSelection() or True
    monkeypatch.setattr(autotune, "DataSelectionWindow", lambda *args: selection)
    window.loadLog()


def parameters_action(window):
    (log_menu,) = window.layout().menuBar().actions()
    (action,) = log_menu.menu().actions()
    return log_menu, action


def test_log_menu_has_no_parameters_to_show_without_a_log(qapp):
    window = autotune.Window()
    log_menu, action = parameters_action(window)

    assert log_menu.text() == "&Log"
    assert action.text() == "&Parameters…"
    assert not action.isEnabled()
    assert not window.parameters_window.isVisible()


def test_log_menu_shows_the_parameters_of_the_log(qapp, temporary_presets, monkeypatch):
    window = autotune.Window()
    window.show()
    load_log(window, X500_LOG, monkeypatch)
    _, action = parameters_action(window)
    assert action.isEnabled()
    assert not window.parameters_window.isVisible()

    action.trigger()

    parameters = window.parameters_window
    assert parameters.isVisible()
    assert parameters.windowTitle() == "Parameters — quadrotor_x500.ulg"
    assert shown_groups(parameters) == ["PX4  (815)"]
    assert "MC_ROLLRATE_P" in shown_parameters(parameters)


def test_open_parameters_window_follows_the_log(qapp, temporary_presets, monkeypatch):
    window = autotune.Window()
    window.show()
    load_log(window, X500_LOG, monkeypatch)
    window.parameters_window.showOnTop()

    load_log(window, VTOL_LOG, monkeypatch)

    parameters = window.parameters_window
    assert parameters.isVisible()
    assert parameters.windowTitle() == "Parameters — vtol_standard.ulg"
    assert shown_groups(parameters) == ["PX4  (1028)"]


class BlockSpy(QObject):
    """Whether a modal window blocks the input to the window."""

    def __init__(self, window):
        super().__init__()
        self.is_blocked = False
        window.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.WindowBlocked, QEvent.WindowUnblocked):
            self.is_blocked = event.type() == QEvent.WindowBlocked
        return False


def test_data_selection_menu_shows_the_parameters_of_its_log(qapp, temporary_presets):
    selection = DataSelectionWindow(X500_LOG)
    selection.show()
    log_menu, action = parameters_action(selection)
    assert log_menu.text() == "&Log"
    assert action.isEnabled()

    action.trigger()

    parameters = selection.parameters_window
    assert parameters.isVisible()
    assert parameters.windowTitle() == "Parameters — quadrotor_x500.ulg"
    assert shown_groups(parameters) == ["PX4  (815)"]


def test_data_selection_parameters_follow_the_browsed_log(qapp, temporary_presets):
    selection = DataSelectionWindow(X500_LOG)
    selection.file_name = VTOL_LOG

    selection.openFile()

    parameters = selection.parameters_window
    assert parameters.windowTitle() == "Parameters — vtol_standard.ulg"
    assert shown_groups(parameters) == ["PX4  (1028)"]


def test_modal_data_selection_does_not_block_its_parameters(
    qapp, temporary_presets, monkeypatch
):
    window = autotune.Window()
    window.show()
    load_log(window, X500_LOG, monkeypatch)
    selection = DataSelectionWindow(X500_LOG)
    of_main_window = window.parameters_window
    of_selection = selection.parameters_window
    blocked = {
        parameters: BlockSpy(parameters)
        for parameters in (of_main_window, of_selection)
    }
    selection.setModal(True)
    selection.show()

    for parameters in (of_main_window, of_selection):
        parameters.show_action.trigger()
        qapp.processEvents()
        # On the QWindow: an event sent to a widget skips the modal check
        QTest.keyClick(parameters.windowHandle(), Qt.Key_R)

    assert blocked[of_main_window].is_blocked
    assert of_main_window.search.text() == ""
    assert not blocked[of_selection].is_blocked
    assert of_selection.search.text() == "r"
