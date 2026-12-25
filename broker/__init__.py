"""Shared GPU Job Broker."""

import logging

__version__ = "0.1.0"

# Quiet by default, for tests and the replay. The service turns logging on.
logging.getLogger(__name__).addHandler(logging.NullHandler())
