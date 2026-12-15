"""v2 defensive privacy exposure auditing system.

Layers (each in its own module, all reusing the frozen ``pilot`` package read-only):

- ``v2.schemas``  : thin V2 envelopes around the unchanged ``pilot.schemas`` models.
- ``v2.prompts``  : universal first-pass audit prompt + lightweight Self-Audit prompt.
- ``v2.pipeline`` : common v0/v1/v2 adapter, deterministic quote/UTF-16 validator,
                    conditional (max 1 extra call) Self-Audit runner and CLI.
- ``v2.policy``   : defensive view computed *outside* the raw report (risk tiers,
                    highlight spans, counterfactual minimal non-disclosure advice).
- ``v2.evaluate`` : dynamic-district, verbatim-quote, bucket-aware scorer and
                    v0/v1/v2 comparison report builder.
"""

from __future__ import annotations

import sys

# The ``pilot`` package is SHA-256 locked. Importing it through v2 must never write
# bytecode caches into protected directories, so bytecode writing is disabled for any
# process that imports v2 (performance cost only, no behavioural change).
sys.dont_write_bytecode = True

__version__ = "2.0.0"
