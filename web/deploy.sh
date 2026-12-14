#!/usr/bin/env bash
# Run on the Mac: build the dashboard, ship it and the server code to the PC, restart the services.
#   web/deploy.sh            build + deploy + restart
#   web/deploy.sh --no-build deploy the last build
set -euo pipefail
cd "$(dirname "$0")"
WEB="$PWD"
HOST="${SAMGPT_HOST:-windows-pc}"

if [[ "${1:-}" != "--no-build" ]]; then
  echo "▸ building the dashboard"
  (cd ui && npm run build >/dev/null)
fi

# The standalone server needs its static files next to it
dist="$WEB/ui/.next/standalone"
[[ -f "$dist/server.js" ]] || { echo "no build found: run without --no-build"; exit 1; }
rm -rf "$dist/.next/static" "$dist/public"
cp -R "$WEB/ui/.next/static" "$dist/.next/static"
[[ -d "$WEB/ui/public" ]] && cp -R "$WEB/ui/public" "$dist/public"

echo "▸ pushing the server code"
(cd "$WEB/.." && ./remote push >/dev/null)

echo "▸ copying the dashboard build"
rsync -az --delete -e "ssh -o ServerAliveInterval=15" "$dist/" "$HOST:SamGPT/web/ui-dist/"

echo "▸ installing and restarting the services"
ssh "$HOST" 'bash ~/SamGPT/web/deploy/install.sh'
echo "✓ deployed: http://100.97.9.97:3000"
