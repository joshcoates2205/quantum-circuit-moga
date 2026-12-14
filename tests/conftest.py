import os
import random
import sys

import numpy as np
import pytest

# Make the modules in src/ importable as top-level modules (gene, individual, nsga2),
# matching how moga.py imports them.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture(autouse=True)
def seeded():
    """Seed Python and NumPy before every test so results are reproducible."""
    random.seed(1234)
    np.random.seed(1234)
