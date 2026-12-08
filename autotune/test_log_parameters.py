"""Tests of the parameters read from a log, by application, and of their search.

Run with:  poetry run pytest test_log_parameters.py
"""

import base64
import json
import lzma
import os
from types import SimpleNamespace

import pytest
from log_parameters import (
    LogParameter,
    fuzzyMatch,
    matchesQuery,
    readParameterGroups,
)
from pyulog import ULog

X500_LOG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "logs", "quadrotor_x500.ulg"
)

PX4_METADATA = """<parameters>
  <group name="Multicopter Rate Control">
    <parameter name="MC_ROLLRATE_P" default="0.15" type="FLOAT">
      <short_desc>Roll rate P gain</short_desc>
      <long_desc>Roll rate proportional gain.
</long_desc>
      <unit>rad/s</unit>
    </parameter>
  </group>
  <group name="SD Logging">
    <parameter name="SDLOG_MODE" default="0" type="INT32">
      <short_desc>Logging Mode</short_desc>
      <values>
        <value code="0">when armed until disarm</value>
        <value code="1">from boot until disarm</value>
      </values>
    </parameter>
  </group>
</parameters>"""

AOS_SETTINGS = [
    {"name": "com.example.camera.CAM_FPS", "type": "int64", "value": 25},
    {"name": "com.example.camera.CAM_CODEC", "type": "string", "value": "h265"},
    {"name": "com.example.radio.a.rf_1.adaptive", "type": "bool", "value": True},
    {
        "name": "com.example.radio.link.mode",
        "type": "int64",
        "value": 6,
        "enum_value": "Mesh",
    },
    {"name": "com.example.radio.a.gain", "type": "float64", "value": 0.1},
    {"name": "hostname", "type": "string", "value": "skynode"},
]
AOS_METADATA = [
    {
        "name": "com.example.camera.CAM_FPS",
        "unit": "Hz",
        "description": {"short": "Frame rate", "long": "Frames sent per second.\n"},
    },
    {"name": "com.example.radio.a.gain", "description": {"short": "Antenna gain"}},
]


def chunked(text, n_chunks=2):
    size = -(-len(text) // n_chunks)
    return [text[i : i + size] for i in range(0, len(text), size)]


def fake_log(px4_metadata=PX4_METADATA, changed_parameters=(), with_aos=True):
    info = {}
    if px4_metadata is not None:
        compressed = lzma.compress(px4_metadata.encode())
        info["metadata_parameter_base64"] = [
            chunked(base64.b64encode(compressed).decode())
        ]
    if with_aos:
        info["aos_settings"] = [chunked(json.dumps(AOS_SETTINGS))]
        info["aos_settings_metadata"] = [chunked(json.dumps(AOS_METADATA))]
    return SimpleNamespace(
        initial_parameters={
            "SDLOG_MODE": 1,
            # 0.15 as PX4 logs it, a float32
            "MC_ROLLRATE_P": 0.15000000596046448,
            "CUSTOM_PARAM": 3,
        },
        changed_parameters=list(changed_parameters),
        msg_info_multiple_dict=info,
    )


def group_named(groups, name):
    return next(group for group in groups if group.name == name)


def parameters_by_name(group):
    return {parameter.name: parameter for parameter in group.parameters}


def test_px4_parameters_come_first_then_each_app():
    groups = readParameterGroups(fake_log())

    assert [group.name for group in groups] == [
        "PX4",
        "AuterionOS",
        "com.example.camera",
        "com.example.radio",
    ]


def test_px4_parameters_are_sorted_with_their_metadata():
    px4 = group_named(readParameterGroups(fake_log()), "PX4")

    assert px4.parameters == (
        LogParameter("CUSTOM_PARAM", "3"),
        LogParameter(
            "MC_ROLLRATE_P",
            "0.15",
            unit="rad/s",
            description="Roll rate P gain",
            long_description="Roll rate proportional gain.",
        ),
        LogParameter(
            "SDLOG_MODE", "1 (from boot until disarm)", description="Logging Mode"
        ),
    )


@pytest.mark.parametrize("px4_metadata", [None, "<parameters><group>"])
def test_px4_values_are_listed_without_readable_metadata(px4_metadata):
    px4 = group_named(readParameterGroups(fake_log(px4_metadata)), "PX4")

    assert px4.parameters == (
        LogParameter("CUSTOM_PARAM", "3"),
        LogParameter("MC_ROLLRATE_P", "0.15"),
        LogParameter("SDLOG_MODE", "1"),
    )


def test_parameter_changed_in_flight_tells_when():
    changes = [
        (12_340_000, "MC_ROLLRATE_P", 0.2),
        (15_000_000, "SDLOG_MODE", 1),
        (20_000_000, "SDLOG_MODE", 0),
    ]
    px4 = parameters_by_name(
        group_named(readParameterGroups(fake_log(changed_parameters=changes)), "PX4")
    )

    assert px4["MC_ROLLRATE_P"].value == "0.15 → 0.2 at 12.3 s"
    # Set again to the value it had at 15 s: not a change
    assert (
        px4["SDLOG_MODE"].value
        == "1 (from boot until disarm) → 0 (when armed until disarm) at 20.0 s"
    )
    assert px4["CUSTOM_PARAM"].value == "3"


def test_app_settings_are_named_within_their_app():
    groups = readParameterGroups(fake_log())

    assert group_named(groups, "com.example.radio").parameters == (
        LogParameter("a.gain", "0.1", description="Antenna gain"),
        LogParameter("a.rf_1.adaptive", "true"),
        LogParameter("link.mode", "6 (Mesh)"),
    )
    assert group_named(groups, "com.example.camera").parameters == (
        LogParameter("CAM_CODEC", "h265"),
        LogParameter(
            "CAM_FPS",
            "25",
            unit="Hz",
            description="Frame rate",
            long_description="Frames sent per second.",
        ),
    )


def test_setting_without_an_app_is_kept():
    groups = readParameterGroups(fake_log())

    assert group_named(groups, "AuterionOS").parameters == (
        LogParameter("hostname", "skynode"),
    )


def test_log_without_app_settings_only_has_px4_parameters():
    groups = readParameterGroups(fake_log(with_aos=False))

    assert [group.name for group in groups] == ["PX4"]


def test_x500_log_parameters():
    (px4,) = readParameterGroups(ULog(X500_LOG, ["no_topic"]))
    parameters = parameters_by_name(px4)

    assert px4.name == "PX4"
    assert len(parameters) == 815
    assert parameters["MC_ROLLRATE_P"].value == "0.1430933"
    assert parameters["MC_AT_START"].value == "0 → 1 at 36.8 s → 0 at 36.8 s"


@pytest.mark.parametrize(
    "query, name",
    [
        ("", "MC_ROLLRATE_P"),
        ("MC_ROLLRATE_P", "MC_ROLLRATE_P"),
        ("mc_rollrate_p", "MC_ROLLRATE_P"),
        ("fwrrp", "FW_RR_P"),
        ("mcrollp", "MC_ROLLRATE_P"),
        ("mcrollp", "MC_ROLL_P"),
        ("rate", "MC_ROLLRATE_P"),
        ("ratep", "MC_ROLLRATE_P"),
        ("p", "MC_ROLLRATE_P"),
        ("ekf2gps", "EKF2_GPS_CHECK"),
        ("rf1freq", "a.rf_1.frequency"),
        ("camfps", "camera-service.CAM_FPS"),
    ],
)
def test_fuzzy_match_finds(query, name):
    assert fuzzyMatch(query, name)


@pytest.mark.parametrize(
    "query, name",
    [
        # In order, but neither following each other nor starting a word
        ("mlp", "MC_ROLLRATE_P"),
        ("rtp", "MC_ROLLRATE_P"),
        ("rrp", "a.network.c2_rx_port"),
        # A single character inside a word
        ("o", "MC_ROLLRATE_P"),
        ("op", "MC_ROLLRATE_P"),
        ("pmc", "MC_ROLLRATE_P"),
        ("mc_rollrate_px", "MC_ROLLRATE_P"),
    ],
)
def test_fuzzy_match_rejects(query, name):
    assert not fuzzyMatch(query, name)


@pytest.mark.parametrize(
    "query, is_found",
    [
        ("", True),
        ("  ", True),
        ("rollp", True),
        ("gain", True),
        ("GAIN roll", True),
        ("p rate", True),
        ("rate pitch", False),
        # Not at the start of a word of the description
        ("ain", False),
        # The long description is not searched: it is not in the list
        ("proportional", False),
    ],
)
def test_query_words_match_the_name_or_the_description(query, is_found):
    parameter = LogParameter(
        "MC_ROLLRATE_P",
        "0.15",
        description="Roll rate P gain",
        long_description="Roll rate proportional gain.",
    )

    assert matchesQuery(query, parameter) == is_found
