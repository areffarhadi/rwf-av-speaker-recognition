"""Location of the model weights: $RWF_WEIGHTS, or <repository>/weights."""
import os

WEIGHTS = os.environ.get("RWF_WEIGHTS") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights")
