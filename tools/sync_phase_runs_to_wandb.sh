#!/usr/bin/env bash
set -euo pipefail
tools=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$tools/../.." && pwd)
experiments=${BLINKMIMIC_EXPERIMENTS_DIR:-"$root/experiments"}
out=${1:-"$PWD/wandb-phase-backfill"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}
export WANDB_ENTITY=${WANDB_ENTITY:-k342700326-}
export WANDB_PROJECT=${WANDB_PROJECT:-blinkmimic}
image=${BLINKMIMIC_WANDB_IMAGE:-blinkmimic:official-d264658-cu128-wandb-pydev}
netrc=${NETRC:-"$HOME/.netrc"}

for phase in 35 4; do
  if [[ $phase == 35 ]]; then
    release="$experiments/BLINKMIMIC-WM-V21-TACDFM-V2-DR-GATES-20261206T212017+0800"
    t0=blind-dr-spider29-3000; t1=tacdfm-v2-dr-spider29-3000
  else
    release="$experiments/BLINKMIMIC-WM-V21-SCALE-SPIDER96-20261207T231805+0800"
    t0=blind-scale-spider96-5000; t1=tacdfm-scale-spider96-5000
  fi
  mapfile -t runs < "$release/pair_paths.txt"
  for arm in T0 T1; do
    if [[ $arm == T0 ]]; then run=${runs[1]}; kind=$t0; else run=${runs[0]}; kind=$t1; fi
    name="phase$phase-$arm-$kind"
    dest="$out/$name"
    mkdir -p "$dest"
    csv="$run/train/train_log.csv"
    summary="$run/eval/phase${phase}_summary.json"
    test -s "$csv" && test -s "$summary"
    printf '0\n' > "$dest/done"
    id=$(printf '%s' "$name" | sha256sum | cut -c1-12)
    args=(--name "$name" --run-id "$id" --tags "phase$phase" "$arm" "backfill" --poll-seconds .1)
    if python3 -c 'import wandb' 2>/dev/null; then
      WANDB_DIR="$dest" python3 "$tools/wandb_csv_watch.py" "${args[@]}" --csv "$csv" --done-file "$dest/done" --summary-json "$summary"
    else
      mounts=()
      if [[ -f "$netrc" ]]; then
        mounts=(-v "$netrc:/tmp/blinkmimic.netrc:ro" -e NETRC=/tmp/blinkmimic.netrc)
      fi
      docker run --rm --network host --user "$(id -u):$(id -g)" --cpus 2 --memory 3g \
        -e HOME=/tmp -e WANDB_DIR=/out -e WANDB_API_KEY -e WANDB_MODE -e WANDB_BASE_URL -e WANDB_ENTITY -e WANDB_PROJECT \
        -e HTTP_PROXY -e HTTPS_PROXY -e ALL_PROXY -e NO_PROXY -e http_proxy -e https_proxy -e all_proxy -e no_proxy \
        -v "$dest:/out" -v "$tools/wandb_csv_watch.py:/watch.py:ro" -v "$csv:/train.csv:ro" -v "$summary:/summary.json:ro" \
        "${mounts[@]}" --entrypoint /opt/venv/bin/python "$image" /watch.py "${args[@]}" \
        --csv /train.csv --done-file /out/done --summary-json /summary.json
    fi
  done
done
