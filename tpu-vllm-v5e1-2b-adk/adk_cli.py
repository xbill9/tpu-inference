"""The adk command with the opentelemetry shim loaded first (see agents/hello_gemma/otel_compat.py).

    python3 adk_cli.py run agents/hello_gemma      python3 adk_cli.py web agents
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agents"))
import hello_gemma.otel_compat  # noqa: E402,F401
from google.adk.cli import main  # noqa: E402

sys.exit(main())
