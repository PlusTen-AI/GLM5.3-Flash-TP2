"""The model's part of the chat side (server/chat.py is the common frame, docs/iface.md §2): GLM-5.3-Flash's template
markers, efforts and reply parser — the common glm47 protocol, server/proto/glm47.py (GLM-5.3 takes the same module).
Stdlib only."""
from proto.glm47 import (CALL, CALL_END, CALLS, CALLS_END, EFFORT_DEFAULT, EFFORT_LEVEL, GRAMMAR,  # noqa: F401
                         KNOWN_ROLES, KWARGS, LEVELS, MSG_STARTS, OFF_CLOSES_THINK, THINK, THINK_END, Parser,
                         prepare_message, template_vars, tool_kwargs)
