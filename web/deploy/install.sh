#!/usr/bin/env bash
# Run on the PC (WSL): installs and (re)starts the two user services.
# They start with WSL's systemd at boot, because linger is on for this user.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
units="$HOME/.config/systemd/user"
mkdir -p "$units"
cp "$here/samgpt-api.service" "$here/samgpt-ui.service" "$units/"
loginctl show-user "$USER" -p Linger | grep -q yes || loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable samgpt-api.service samgpt-ui.service >/dev/null
systemctl --user restart samgpt-api.service samgpt-ui.service
sleep 2
systemctl --user --no-pager --lines=0 status samgpt-api.service samgpt-ui.service | grep -E "●|Active:"
