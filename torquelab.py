"""Backward-compatible imports and CLI for the modular TorqueLab ML package."""
import torquelab_ml as _api

from torquelab_ml import *  # noqa: F401,F403

__all__ = _api.__all__


if __name__ == "__main__":
    from torquelab_ml.cli import main

    raise SystemExit(main())
