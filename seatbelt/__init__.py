"""
Seatbelt — judge open-ended model replies.

Inspect calls the model and the judges. Seatbelt reads the log and decides
the label. The command is ``seatbelt run``.
"""

from seatbelt._version import __version__
from seatbelt.pipeline import PipelineResult, evaluate

__all__ = ["PipelineResult", "__version__", "evaluate"]
