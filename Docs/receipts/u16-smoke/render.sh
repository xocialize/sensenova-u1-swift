#!/bin/sh
# render.sh TAG WEIGHTS STEPS CFG [only-names...]  -> out/TAG__name.npy, logs/TAG__name.log
W=$(cd "$(dirname "$0")" && pwd); CLI=/Volumes/Satechi/Development/mlxengine-image/PROD/sensenova-u1-swift/.build/release/sensenova-cli
TAG=$1; WT=$2; STEPS=$3; CFG=$4; shift 4; ONLY="$*"
while IFS='|' read -r name prompt; do
  [ -n "$ONLY" ] && ! echo " $ONLY " | grep -q " $name " && continue
  [ -f "$W/out/${TAG}__$name.npy" ] && continue
  "$CLI" --weights "$WT" --prompt "$prompt" --steps $STEPS --cfg $CFG --seed 42 --width 1024 --height 1024 --out "$W/out/${TAG}__$name.npy" > "$W/logs/${TAG}__$name.log" 2>&1 || echo "FAIL $TAG $name"
  grep -E "total|peak" "$W/logs/${TAG}__$name.log" | tr '\n' ' '; echo " <- $TAG $name"
done < "$W/prompts.txt"
