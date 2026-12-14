#!/bin/bash
# Forward the robot's 127.0.0.1:8765 to the Thor server's 127.0.0.1:8765 (ROBOT_API.md).
# Set THOR_SSH first, e.g. export THOR_SSH=user@thor-address
# Runs in the foreground; Ctrl+C closes it. Don't run it at the same time as fake_server.py (both use port 8765).
: "${THOR_SSH:?set THOR_SSH=user@thor-address}"
exec autossh -M 0 -N -o "ServerAliveInterval 15" -o "ServerAliveCountMax 3" -o "ExitOnForwardFailure yes" \
    -L 8765:localhost:8765 "$THOR_SSH"
