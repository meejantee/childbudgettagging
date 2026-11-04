import os
import streamlit.components.v1 as components

_PARENT_DIR = os.path.dirname(os.path.abspath(__file__))
_TREE_SELECT_COMPONENT = components.declare_component("tree_select", path=_PARENT_DIR)

def tree_select(tree_data, default_selected=None, key=None):
    """
    Renders an instant, 0ms-latency client-side hierarchy checklist in the browser.
    Returns the list of selected target IDs without reloading Python on every toggle.
    """
    if default_selected is None:
        default_selected = []
    return _TREE_SELECT_COMPONENT(
        tree=tree_data,
        default_selected=default_selected,
        key=key,
        default=default_selected
    )
