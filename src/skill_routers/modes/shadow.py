"""Shadow: routes every turn in the background and journals it. Never changes the agent's turn."""
from .base import Coupling


class Shadow(Coupling):
    name = "shadow"
    # The base class already does exactly this: on_turn starts the route and returns None.
