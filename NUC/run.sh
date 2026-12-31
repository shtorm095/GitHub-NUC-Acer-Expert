#!/bin/bash
set -eu
umask 077
read -r EX9_LINK EX9_CHUNK EX9_GPU < /duo/expert09/mode
export EX9_NAT=bridge EX9_LINK EX9_CHUNK EX9_GPU
export LLAMA_KV_ROWS_DISABLE=1
export EX9_STATE_DIR=/duo/expert09/profiles
unset EX9_TEST EX9_VK_TEST EX9_PIPE
: >/tmp/expert09.log
: >/tmp/expert09-weights.log
record() {
    local line count=0 weights=0
    while IFS= read -r line; do
        case "$line" in
            EX9*)
                if [[ $line == *weight_resume=* || $line == *reused_bytes=* ]]; then
                    if [[ $line == *weight_resume=* ]] || (( ++weights > 256 )); then
                        : >/tmp/expert09-weights.log
                        weights=0
                    fi
                    printf '%.450s\n' "$line" >>/tmp/expert09-weights.log
                fi
                if (( ++count > 500 )); then : >/tmp/expert09.log; count=1; fi
                printf '%(%F %T)T %.450s\n' -1 "$line" >>/tmp/expert09.log ;;
            *) printf '%s\n' "$line" >&2 ;;
        esac
    done
}
exec /duo/expert09/llama-server "$@" -ngl 0 --no-repack -ub 256 > >(record) 2>&1
