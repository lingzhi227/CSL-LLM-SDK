"""The SDK's collectives (framework/gen/collectives.py) under the name this model's generators, references and tests import."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))          # the repository root
from framework.gen.collectives import *                                # noqa: E402,F401,F403
