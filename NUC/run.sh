#!/bin/bash
set -eu
umask 077
read -r EX9_LINK EX9_CHUNK EX9_GPU < /duo/expert09/mode
export EX9_NAT=bridge EX9_LINK EX9_CHUNK EX9_GPU
unset EX9_TEST EX9_VK_TEST EX9_PIPE
: >/tmp/expert09.log
record() {
    local line count=0
    while IFS= read -r line; do
        case "$line" in
            EX9*)
                if (( ++count > 500 )); then : >/tmp/expert09.log; count=1; fi
                printf '%(%F %T)T %.450s\n' -1 "$line" >>/tmp/expert09.log ;;
        esac
    done
}
exec /duo/expert09/llama-server "$@" -ngl 0 --no-repack -ub 256 > >(record) 2>&1
