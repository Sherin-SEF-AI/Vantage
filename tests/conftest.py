"""One QApplication for the whole session: Qt objects created while an earlier application was alive (the theme
manager, cached icons) do not survive that application being destroyed between test modules. Settings go to a
throw-away config folder."""
import os
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
# no OpenCL context on the GPU in tests (about 260 MiB per process on an NVIDIA card), whichever module imports cv2 first
os.environ.setdefault('OPENCV_OPENCL_RUNTIME', 'disabled')
# never read or write the user's real settings (~/.config/Vantage) from a test
os.environ['XDG_CONFIG_HOME'] = tempfile.mkdtemp(prefix='vantage-test-cfg-')
os.environ['XDG_DATA_HOME'] = tempfile.mkdtemp(prefix='vantage-test-data-')     # (downloaded models: never the user's)
# the assistant: never the system keyring, never a real key from the environment (tests talk to tests/fake_groq.py)
os.environ['VANTAGE_NO_KEYRING'] = '1'
os.environ.pop('GROQ_API_KEY', None)
os.environ.pop('VANTAGE_ASSISTANT_URL', None)
# ... and never a real Anthropic key, token or endpoint (the Claude tests talk to tests/fake_anthropic.py)
for _k in ('ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_BASE_URL', 'VANTAGE_CLAUDE_URL'):
    os.environ.pop(_k, None)

import pytest


def _perf_factor() -> float:
    """VANTAGE_PERF_FACTOR: how many times slower than the development machine this one may be (1 by default; CI
    sets 5). Never below 1, so a typing mistake cannot tighten a budget."""
    try:
        f = float(os.environ.get('VANTAGE_PERF_FACTOR', '') or 1.0)
    except ValueError:
        return 1.0
    return f if f >= 1.0 else 1.0                       # (also turns NaN into 1)


PERF_FACTOR = _perf_factor()


@pytest.fixture(scope='session', autouse=True)
def _qt_app():
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(scope='session')
def perf_factor() -> float:
    """Multiply a wall-clock budget by this in a test marked `perf`: `assert took < 0.05 * perf_factor`. The
    budgets are the development machine's; a shared CI runner is several times slower and far less even."""
    return PERF_FACTOR
