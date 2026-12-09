#!/usr/bin/env bash
# Thin dispatch for the authorized, bounded Wuji 3tasks smoke on s4.
set -euo pipefail

image=blinkmimic:wuji-tacdfm-mw317
node=s4-zycheng
remote_root=/home/zycheng/projects/blinkmimic_wuji_remote
donor=/home/zycheng/projects/blink_probe_scaling_20261120
ssh_args=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ConnectTimeout=8)
ssh_command="ssh ${ssh_args[*]}"

worker() {
    local work=$1 uuid=$2 expected_id=$3
    [[ $work == "$remote_root/"* && ${work#"$remote_root/"} =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$ ]]
    local name="blinkmimic-wuji-$(basename "$work" | tr '[:upper:]+' '[:lower:]-')"
    cd "$work"
    exec 9>"$remote_root/.gpu-$uuid.lock"
    flock -n 9
    nvidia-smi -i "$uuid" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv > output/gpu.before
    test -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)"
    test "$(nvidia-smi -i "$uuid" --query-gpu=utilization.gpu --format=csv,noheader,nounits)" = 0
    test "$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 128
    test "$(docker image inspect --format '{{.Id}}' "$image")" = "$expected_id"
    nvidia-smi -i "$uuid" --query-gpu=name --format=csv,noheader | grep -q 'RTX 5880 Ada'

    local -a launch=(docker run --rm --name "$name" --network none --gpus "device=$uuid"
        --user "$(id -u):$(id -g)" --cpus 12 --memory 64g --shm-size 1g --security-opt no-new-privileges
        -e CUDA_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 -e MUJOCO_GL=disable
        -e GRASP_WARP_CONDITIONAL=0 -e GRASP_WARP_CAPTURE=0
        -e HOME=/tmp -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1
        -e WARP_CACHE_PATH=/cache/warp -e XDG_CACHE_HOME=/cache
        -e PYTHONPATH=/source/repo/src:/source/native:/source/ref/training:/source/ref/vendor/flashdex:/source/ref/vendor/rsl_rl_flashsac
        --mount "type=bind,src=$work/source,dst=/source,readonly"
        --mount "type=bind,src=$work/inputs/train_3tasks.json,dst=/grasp/train_3tasks.json,readonly"
        --mount "type=bind,src=$donor/assets,dst=/grasp/assets,readonly"
        --mount "type=bind,src=$donor/data/wuji,dst=/grasp/data/wuji,readonly"
        --mount "type=bind,src=$work/inputs/atlas,dst=/atlas,readonly"
        --mount "type=bind,src=$remote_root/cache,dst=/cache"
        --mount "type=bind,src=$work/output,dst=/results"
        --entrypoint /opt/wuji-venv/bin/python "$expected_id"
        -u -m blinkmimic.wuji.train --manifest /grasp/train_3tasks.json --atlas /atlas --output /results
        --actor_mode tac --worlds_per_clip 16 --buffer 512 --wm_batch 512 --wm_batches 6 --pi_batch 256
        --wm_only_iters 3 --critic_epochs 5 --pi_ema 0.99 --amp bf16 --cuda_graph --iterations 10 --eval_interval 10)
    local monitor="" supervisor="" rc=0
    stop_own() {
        if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; fi
        if [[ -n $supervisor ]]; then docker stop --time 4 "$name" >/dev/null 2>&1 || true; fi
    }
    trap stop_own EXIT
    trap 'exit 143' HUP INT TERM
    printf '%q ' "${launch[@]}" > output/command.sh
    date -Iseconds > output/start.txt
    nvidia-smi -i "$uuid" --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits \
        -lms 500 > output/gpu.csv 9>&- &
    monitor=$!
    timeout --signal=TERM --kill-after=12 2700 "${launch[@]}" > output/run.log 2>&1 9>&- &
    supervisor=$!
    printf '%s\n' "$supervisor" > output/supervisor.pid
    while kill -0 "$supervisor" 2>/dev/null; do
        sleep 4
        if [[ -z $(docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null) ]]; then continue; fi
        local memory foreign own
        memory=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
        own=$(docker top "$name" -eo pid 2>/dev/null | tail -n +2 || true)
        foreign=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
        if (( memory > 46080 )) || (( $(du -sm output | cut -f1) > 6144 )); then
            printf 'Resource bound exceeded (%s MiB on GPU).\n' "$memory" >> output/supervisor.log
            docker stop --time 4 "$name" >/dev/null
            break
        fi
        # Check known container processes again if the first sample raced with their startup.
        if [[ -n $foreign && -n $own ]]; then
            local unmatched
            unmatched=$(comm -23 <(printf '%s\n' "$foreign" | sort) <(docker top "$name" -eo pid 2>/dev/null | awk 'NR>1 {print $1}' | sort) || true)
            if [[ -n $unmatched ]] && docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null | grep -qx true; then
                printf 'Foreign process on assigned GPU %s: %s\n' "$uuid" "$unmatched" >> output/supervisor.log
                docker stop --time 4 "$name" >/dev/null
                break
            fi
        fi
    done
    wait "$supervisor" || rc=$?
    stop_own
    supervisor=""
    trap - EXIT HUP INT TERM
    printf '%s\n' "$rc" > output/container.exit
    date -Iseconds > output/end.txt
    nvidia-smi -i "$uuid" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv > output/gpu.after
    nvidia-smi -i "$uuid" --query-compute-apps=gpu_uuid,pid --format=csv > output/compute.after
    if ((rc == 0)); then
        python3 "$work/source/repo/tools/summarize_wuji_dispatch.py" output >> output/supervisor.log 2>&1 || rc=$?
    fi
    printf '%s\n' "$rc" > output/exit.txt
    (cd output && find . -type f ! -name payload.sha256 -print0 | sort -z | xargs -0 sha256sum > payload.sha256)
    return "$rc"
}

if [[ ${1:-} == --worker ]]; then shift; worker "$@"; exit; fi

if [[ $# != 5 ]]; then
    echo "Usage: $0 OUTPUT_DIR STAGE0_DIR TACDFM_CHECKOUT GPU_UUID RUN_ID" >&2
    exit 2
fi
output=$(realpath -m "$1")
stage=$(realpath "$2")
ref=$(realpath "$3")
uuid=$4
run_id=$5
[[ $run_id =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$ && $uuid =~ ^GPU-[a-f0-9-]{36}$ ]]
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
test -z "$(git -C "$repo" status --porcelain)"
test -z "$(git -C "$ref" status --porcelain)"
mkdir "$output"
work="$remote_root/$run_id"
connect() { ssh "${ssh_args[@]}" "$node" "$@"; }

image_id=$(docker image inspect --format '{{.Id}}' "$image")
remote_id=$(connect "docker image inspect --format '{{.Id}}' $image 2>/dev/null || true")
if [[ -z $remote_id ]]; then
    encoder=${WUJI_ZSTD:-zstd}
    command -v "$encoder" >/dev/null
    timeout 3600 docker save "$image" | "$encoder" -T4 -3 | connect \
        "set -eu; mkdir -p '$remote_root'; cd '$remote_root'; flock -x .image.lock bash -o pipefail -c 'zstd -d | docker load'" \
        > "$output/image.log" 2>&1
fi
test "$(connect "docker image inspect --format '{{.Id}}' $image")" = "$image_id"
printf '%s\n' "$image_id" > "$output/image-id.txt"

connect "mkdir -p '$remote_root/cache'; mkdir '$work' && mkdir -p '$work/source/repo' '$work/source/ref' '$work/inputs/atlas' '$work/output'"
git -C "$repo" rev-parse HEAD > "$output/source-commit.txt"
git -C "$ref" rev-parse HEAD > "$output/reference-commit.txt"
cp "$stage/logs/dex_supermimic_sha.txt" "$output/simulator-commit.txt"
date -Iseconds > "$output/sync.start"
exclude=(--exclude=.git --exclude=__pycache__ --exclude='*.pyc')
rsync -a "${exclude[@]}" -e "$ssh_command" "$repo/src" "$repo/tools" "$node:$work/source/repo/"
rsync -a "${exclude[@]}" -e "$ssh_command" "$stage/.runtime/dex-supermimic/src/" "$node:$work/source/native/"
rsync -a "${exclude[@]}" -e "$ssh_command" "$ref/training" "$ref/vendor" "$node:$work/source/ref/"
rsync -a -e "$ssh_command" "$stage/data/grasp/train_3tasks.json" "$node:$work/inputs/"
rsync -a -e "$ssh_command" "$stage/cache/atlas/" "$node:$work/inputs/atlas/"
date -Iseconds > "$output/sync.end"
sed '/  train_3tasks\.json$/d' "$stage/logs/grasp_input.sha256" | connect \
    "cd '$donor' && sha256sum --check --quiet -" > "$output/input-check.log" 2>&1
( cd "$stage/data/grasp" && sha256sum train_3tasks.json ) | connect \
    "cd '$work/inputs' && sha256sum --check --quiet -"

rc=0
connect "bash '$work/source/repo/tools/dispatch_s4_wuji.sh' --worker '$work' '$uuid' '$image_id'" || rc=$?
rsync -a -e "$ssh_command" "$node:$work/output/" "$output/"
if [[ -f $output/payload.sha256 ]]; then
    (cd "$output" && sha256sum --check --quiet payload.sha256)
    connect "test -f '$work/output/payload.sha256' && rm -rf -- '$work'"
else
    printf 'Remote checksum manifest is missing. Remote run preserved at %s.\n' "$work" >&2
    exit 1
fi
exit "$rc"
