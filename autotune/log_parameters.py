"""Parameters of a log by application: those of PX4, then the settings of each
AuterionOS app, with the unit and the description the log gives for them, and
the search over them. No Qt.
"""

import base64
import binascii
import json
import lzma
import re
import xml.etree.ElementTree as ElementTree  # nosec B405
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

kPx4Group = "PX4"
# Settings are named <app>.<setting>, the app being a reverse domain name of
# three parts: com.example.camera.CAM_FPS
kAosAppNameParts = 3
kAosFallbackGroup = "AuterionOS"


@dataclass(frozen=True)
class LogParameter:
    name: str
    value: str
    unit: str = ""
    description: str = ""
    long_description: str = ""


@dataclass(frozen=True)
class ParameterGroup:
    name: str
    parameters: tuple


def readParameterGroups(log):
    """The parameters of a pyulog ULog: PX4 first, then the AuterionOS apps."""
    groups = [ParameterGroup(kPx4Group, px4Parameters(log)), *aosGroups(log)]
    return [group for group in groups if group.parameters]


def loggedJsonList(log, key):
    """Entries of the JSON lists logged as info messages, each one split into
    string chunks."""
    entries = []
    for chunks in log.msg_info_multiple_dict.get(key, []):
        entries.extend(json.loads("".join(chunks)))
    return entries


def px4Parameters(log):
    metadata = px4Metadata(log)
    parameters = []
    for name in sorted(log.initial_parameters):
        element = metadata.get(name)
        labels = {} if element is None else px4ValueLabels(element)
        values = [(log.initial_parameters[name], None)]
        for timestamp, changed_name, changed_value in log.changed_parameters:
            if changed_name == name and changed_value != values[-1][0]:
                values.append((changed_value, timestamp))
        parameters.append(
            LogParameter(
                name=name,
                value=" → ".join(
                    px4ValueText(value, labels)
                    + ("" if timestamp is None else f" at {timestamp * 1e-6:.1f} s")
                    for value, timestamp in values
                ),
                unit=childText(element, "unit"),
                description=childText(element, "short_desc"),
                long_description=childText(element, "long_desc"),
            )
        )
    return tuple(parameters)


def px4Metadata(log):
    """<parameter> element of each PX4 parameter the log describes."""
    metadata = {}
    for chunks in log.msg_info_multiple_dict.get("metadata_parameter_base64", []):
        try:
            # Of a log the user opens. ElementTree fetches no external entity,
            # and expat stops the expansion of nested ones since 2.4.1
            root = ElementTree.fromstring(  # nosec B314
                lzma.decompress(base64.b64decode("".join(chunks)))
            )
        except (binascii.Error, lzma.LZMAError, ElementTree.ParseError):
            # The descriptions are a bonus: the values are still worth showing
            continue
        for element in root.iter("parameter"):
            metadata[element.get("name")] = element
    return metadata


def px4ValueLabels(element):
    return {value.get("code"): value.text for value in element.iter("value")}


def px4ValueText(value, labels):
    if isinstance(value, float):
        # Logged as a float32: its shortest representation, not 0.15000000596
        return str(np.float32(value))
    return withLabel(str(value), labels.get(str(value)))


def withLabel(text, label):
    return f"{text} ({label})" if label else text


def childText(element, tag):
    if element is None:
        return ""
    return (element.findtext(tag) or "").strip()


def aosGroups(log):
    metadata = {
        entry["name"]: entry for entry in loggedJsonList(log, "aos_settings_metadata")
    }
    parameters_of = {}
    for setting in loggedJsonList(log, "aos_settings"):
        app, name = splitAosName(setting["name"])
        entry = metadata.get(setting["name"], {})
        description = entry.get("description", {})
        value = setting["value"]
        parameters_of.setdefault(app, []).append(
            LogParameter(
                name=name,
                value=withLabel(
                    value if isinstance(value, str) else json.dumps(value),
                    setting.get("enum_value"),
                ),
                unit=entry.get("unit", ""),
                description=description.get("short", "").strip(),
                long_description=description.get("long", "").strip(),
            )
        )
    return [
        ParameterGroup(app, tuple(sorted(parameters, key=lambda p: p.name)))
        for app, parameters in sorted(parameters_of.items())
    ]


def splitAosName(full_name):
    parts = full_name.split(".")
    if len(parts) <= kAosAppNameParts:
        return kAosFallbackGroup, full_name
    return ".".join(parts[:kAosAppNameParts]), ".".join(parts[kAosAppNameParts:])


def matchesQuery(query, parameter):
    """Whether each word of the query is found in the name of the parameter
    (see fuzzyMatch) or starts a word of its description."""
    return all(
        fuzzyMatch(word, parameter.name) or startsWordOf(word, parameter.description)
        for word in query.split()
    )


def fuzzyMatch(query, text):
    """Whether the characters of query are found in this order in text, each one
    right after the previous one or at the start of a word: "fwrrp" matches
    "FW_RR_P". The first two can also be together inside a word: "rate" matches
    "MC_ROLLRATE_P", while "p" does not match every name with a p in it.

    Tighter than any subsequence, which "rrp" would find in 56 parameters of a
    fixed-wing log instead of 4.
    """
    query = query.lower()
    text = text.lower()
    if not query:
        return True

    def startsWord(text_index):
        return text_index == 0 or not text[text_index - 1].isalnum()

    @lru_cache(maxsize=None)
    def matchesAt(query_index, text_index):
        if text[text_index] != query[query_index]:
            return False
        if query_index + 1 == len(query):
            return True
        return any(
            matchesAt(query_index + 1, next_index)
            for next_index in range(text_index + 1, len(text))
            if next_index == text_index + 1 or startsWord(next_index)
        )

    return any(
        (
            matchesAt(0, text_index)
            if startsWord(text_index)
            else len(query) > 1
            and text[text_index : text_index + 2] == query[:2]
            and matchesAt(1, text_index + 1)
        )
        for text_index in range(len(text))
    )


def startsWordOf(prefix, text):
    return re.search(r"\b" + re.escape(prefix), text, re.IGNORECASE) is not None
