#!/bin/bash
# Run on the Mac around the foreground experiment command (including ssh).
# One high ping on success, three low tones on failure or interruption.
if [ "$#" -eq 0 ]; then
    echo "Usage: $0 command [arguments ...]" >&2
    exit 2
fi

notify_exit() {
    local status=$?
    trap - EXIT INT TERM HUP
    if [ "$status" -eq 0 ]; then
        echo "Command completed." >&2
        /usr/bin/afplay /System/Library/Sounds/Ping.aiff || printf '\a' >&2
    else
        echo "Command stopped (exit $status)." >&2
        for tone in 1 2 3; do
            /usr/bin/afplay /System/Library/Sounds/Basso.aiff || printf '\a' >&2
            sleep 0.15
        done
    fi
    exit "$status"
}

trap notify_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
"$@"
