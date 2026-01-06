import os
import sys

# Ensure project root is on sys.path so `import backend.app` works when pytest
# runs from the tests directory or other contexts
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

