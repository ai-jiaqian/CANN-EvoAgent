"""Shared defaults for built-in Memory profiles.

Defaults remain explicit in every resolved component config. This module keeps
semantically identical defaults from drifting between selection and learning.
"""

#: Optimistic initial Utility for a Memory with no learned estimate.
DEFAULT_Q_INIT = 0.5
