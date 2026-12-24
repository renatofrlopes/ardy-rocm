"""Run by tests/test_launch_env.py through Invoke-ArdyScript; prints its arguments and exits with code 3."""

import json
import os
import sys

print(json.dumps({"args": sys.argv[1:], "unbuffered": os.environ.get("PYTHONUNBUFFERED")}))
sys.exit(3)
