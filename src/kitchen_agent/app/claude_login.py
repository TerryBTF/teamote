"""Sign in the Claude Code CLI that claude-agent-sdk bundles (used by --planner claude).

    uv run python -m kitchen_agent.app.claude_login          # opens the browser; approve, done
"""
import os
import sys
from pathlib import Path

import claude_agent_sdk

cli = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"
if not cli.exists():
    sys.exit(f"bundled Claude Code CLI not found at {cli}")
os.execv(str(cli), [str(cli), "auth", "login", *sys.argv[1:]])
