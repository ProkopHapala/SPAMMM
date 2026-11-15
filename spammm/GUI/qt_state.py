"""Generic Qt widget <-> dict(JSON) state serialization.

Same idea as ChargeRingsGUI.get_param_values()/set_param_values(), but
type-dispatched so one registry covers the whole side panel — not just spins.

Registry: {name: widget} or {name: (getter, setter)} for non-widget state
(e.g. a color stored in a python list). Missing keys on load are skipped;
extra keys in the dict are ignored — old/new save files stay compatible.
"""
from PyQt5 import QtWidgets

__all__ = ['widgets_to_dict', 'dict_to_widgets']


def _get(w):
    if isinstance(w, tuple):                                     # (getter, setter)
        return w[0]()
    if isinstance(w, QtWidgets.QComboBox):
        return w.currentText()
    if isinstance(w, QtWidgets.QAbstractButton):
        return w.isChecked()
    if isinstance(w, QtWidgets.QLineEdit):
        return w.text()
    return w.value()                                             # QSpinBox / QDoubleSpinBox


def _set(w, v):
    if isinstance(w, tuple):
        w[1](v); return
    if isinstance(w, QtWidgets.QComboBox):
        w.setCurrentText(str(v)); return
    if isinstance(w, QtWidgets.QAbstractButton):
        w.setChecked(bool(v)); return
    if isinstance(w, QtWidgets.QLineEdit):
        w.setText(str(v)); return
    w.setValue(int(round(v)) if isinstance(w, QtWidgets.QSpinBox) else float(v))


def widgets_to_dict(widgets):
    """{name: JSON-able value} for every registered widget."""
    return {name: _get(w) for name, w in widgets.items()}


def dict_to_widgets(widgets, state):
    """Restore registered widgets from a saved dict (signals blocked — caller
    must re-read derived state and redraw once afterwards)."""
    for name, w in widgets.items():
        if name not in state:
            continue
        if hasattr(w, 'blockSignals'):
            w.blockSignals(True)
        try:
            _set(w, state[name])
        finally:
            if hasattr(w, 'blockSignals'):
                w.blockSignals(False)
