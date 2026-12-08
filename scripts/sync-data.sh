#!/bin/sh
set -eu

# RUN is both a local relative path and a Hub filter. Reject globs and
# parent traversal so the filter stays within the named folder.
run=${RUN:-}
if [ -n "$run" ]; then
    case "$run" in
        *[!A-Za-z0-9_./-]*|*/../*|*/..|*/./*|*/.|*//*|*/)
            echo "Invalid RUN: $run" >&2; exit 2 ;;
        experimental/?*|numerical/?*|derived/?*) ;;
        *) echo 'Use RUN=experimental/<id>, numerical/<id>, or derived/<id>' >&2; exit 2 ;;
    esac
fi

set -- hf download "$HF_DATASET" --type dataset --revision "$REVISION" --local-dir "$DATA_DIR"
if [ -n "$run" ]; then
    set -- "$@" --include "$run/*"
fi
"$@"
mkdir -p "$DATA_DIR/experimental" "$DATA_DIR/numerical" "$DATA_DIR/derived"
