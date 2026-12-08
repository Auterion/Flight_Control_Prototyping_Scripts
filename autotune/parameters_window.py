"""Window listing the parameters of the log, in a group per application that
can be collapsed, with a search over all of them."""

import html

from log_parameters import matchesQuery
from PyQt5.QtWidgets import (
    QAction,
    QDialog,
    QLineEdit,
    QMenuBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

kColumns = ("Parameter", "Value", "Unit", "Description")
kColumnWidths = (250, 180, 90)
kWindowSize = (1000, 700)


class ParametersWindow(QDialog):
    """Not modal: the parameters stay next to the window they are opened from,
    its parent. A modal parent blocks every window but its own."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.show_action = QAction("&Parameters…", self)
        self.show_action.triggered.connect(self.showOnTop)
        self.search = QLineEdit()
        self.search.setPlaceholderText(
            'Search: "fwrrp" finds FW_RR_P, "airspeed trim" both words'
        )
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filterParameters)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(kColumns)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        for column, width in enumerate(kColumnWidths):
            self.tree.setColumnWidth(column, width)

        layout = QVBoxLayout()
        layout.addWidget(self.search)
        layout.addWidget(self.tree)
        self.setLayout(layout)
        self.resize(*kWindowSize)
        self.showParameters([], None)

    def showParameters(self, groups, log_name):
        self.setWindowTitle(f"Parameters — {log_name}" if log_name else "Parameters")
        self.show_action.setEnabled(log_name is not None)
        self.tree.clear()
        # (group, its item, the items of its parameters)
        self.group_rows = []
        # Of each group, None when not searching
        self.expanded_before_search = None
        for group in groups:
            group_item = QTreeWidgetItem(self.tree)
            group_item.setFirstColumnSpanned(True)
            font = group_item.font(0)
            font.setBold(True)
            group_item.setFont(0, font)
            parameter_items = [
                parameterItem(group_item, parameter) for parameter in group.parameters
            ]
            self.group_rows.append((group, group_item, parameter_items))
        self.filterParameters(self.search.text())

    def filterParameters(self, query):
        is_searching = bool(query.strip())
        for group, group_item, parameter_items in self.group_rows:
            n_found = 0
            for parameter, item in zip(group.parameters, parameter_items):
                is_found = matchesQuery(query, parameter)
                item.setHidden(not is_found)
                n_found += is_found
            group_item.setHidden(n_found == 0)
            count = f"{n_found} of {len(parameter_items)}" if is_searching else n_found
            group_item.setText(0, f"{group.name}  ({count})")
        self.showFoundParameters(is_searching)

    def showFoundParameters(self, is_searching):
        """Expand the groups when a search starts and give them back their state
        when it ends: in between, a group collapsed by the user stays so."""
        group_items = [group_item for _, group_item, _ in self.group_rows]
        if is_searching and self.expanded_before_search is None:
            self.expanded_before_search = [item.isExpanded() for item in group_items]
            # Not expandAll(), which leaves out the groups hidden for now
            for item in group_items:
                item.setExpanded(True)
        elif not is_searching and self.expanded_before_search is not None:
            for item, was_expanded in zip(group_items, self.expanded_before_search):
                item.setExpanded(was_expanded)
            self.expanded_before_search = None

    def logMenuBar(self):
        """Menu bar for the window these parameters are opened from."""
        menu_bar = QMenuBar()
        menu_bar.addMenu("&Log").addAction(self.show_action)
        return menu_bar

    def showOnTop(self):
        self.show()
        self.raise_()
        self.activateWindow()

    def showEvent(self, event):
        super().showEvent(event)
        self.search.setFocus()
        self.search.selectAll()


def parameterItem(group_item, parameter):
    item = QTreeWidgetItem(
        group_item,
        [parameter.name, parameter.value, parameter.unit, parameter.description],
    )
    tooltip = parameterToolTip(parameter)
    for column in range(len(kColumns)):
        item.setToolTip(column, tooltip)
    return item


def parameterToolTip(parameter):
    value = f"{parameter.name} = {parameter.value} {parameter.unit}".strip()
    paragraphs = [value, parameter.description, parameter.long_description]
    # Rich text, for Qt to wrap the long lines
    return "<qt>" + "".join(
        f"<p>{html.escape(paragraph).replace(chr(10), '<br>')}</p>"
        for paragraph in paragraphs
        if paragraph
    )
