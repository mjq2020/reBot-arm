#!/bin/sh
# Run on the workstation. Closing SSH also closes the board-side viewer's terminal.
set -eu
exec ssh -t -p "${GRASP_SSH_PORT:-22022}" "${GRASP_SSH_HOST:-root@192.168.66.14}" \
    'exec /userdata/rebot-grasp/continuous/grasp-loop watch'
