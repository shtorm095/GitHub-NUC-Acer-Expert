#!/bin/bash
set -eu
umask 077
read -r EX9_LINK EX9_CHUNK EX9_GPU < /duo/expert09/mode
export EX9_NAT=bridge EX9_LINK EX9_CHUNK EX9_GPU
export LLAMA_KV_ROWS_DISABLE=1
unset EX9_TEST EX9_VK_TEST EX9_PIPE
: >/tmp/expert09-weights.log
: >/tmp/expert09.prev
record() {
    local line count=0 weights=0 capture="" total=0 piped=0 split=0 late=0 busy=0 fallback=0
    exec 4>/tmp/expert09.log
    while IFS= read -r line; do
        if [[ $line =~ ^EX9_MARK_([a-zA-Z0-9]{12})_(begin|end)$ ]]; then
            local dest=/tmp/ex9.${BASH_REMATCH[1]}
            if [[ -d $dest && ! -L $dest ]]; then
                if [[ ${BASH_REMATCH[2]} == begin ]]; then
                    if [[ -n $capture ]]; then exec 5>&-; fi
                    capture=$dest
                    exec 5>"$dest/events"
                    : >"$dest/begin"
                elif [[ $capture == "$dest" ]]; then
                    exec 5>&-
                    capture=""
                    : >"$dest/end"
                fi
            fi
            continue
        fi
        case "$line" in
            EX9*)
                if [[ -n $capture ]]; then printf '%s\n' "$line" >&5; fi
                case "$line" in
                    *' mode=pipeline') ((++piped));;
                    *' mode=split') ((++split));;
                    *' mode=late_local'|*' mode=calibrate_late') ((++late));;
                    *' mode=busy_local') ((++busy));;
                    *' mode=fallback') ((++fallback));;
                esac
                if [[ $line == *weight_resume=* || $line == *reused_bytes=* ]]; then
                    if [[ $line == *weight_resume=* ]] || (( ++weights > 256 )); then
                        : >/tmp/expert09-weights.log
                        weights=0
                    fi
                    printf '%.450s\n' "$line" >>/tmp/expert09-weights.log
                fi
                if (( ++count > 500 )); then
                    mv -f /tmp/expert09.log /tmp/expert09.prev
                    exec 4>/tmp/expert09.log
                    count=1
                fi
                printf '%(%F %T)T %s total=%d pipeline_total=%d split_total=%d late_total=%d busy_total=%d fallback_total=%d\n' -1 "$line" "$((++total))" "$piped" "$split" "$late" "$busy" "$fallback" >&4
                ;;
            *) printf '%s\n' "$line" >&2 ;;
        esac
    done
}
exec /duo/expert09/llama-server "$@" -ngl 0 --no-repack -ub 256 > >(record) 2>&1
