"""Minimal stand-in for the CVLface BaseAligner (only what inference needs)."""
import torch


class BaseAligner(torch.nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config

    @property
    def device(self):
        return next(self.parameters()).device
