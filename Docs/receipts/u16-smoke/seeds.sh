#!/bin/sh
W=$(cd "$(dirname "$0")" && pwd); CLI=/Volumes/Satechi/Development/mlxengine-image/PROD/sensenova-u1-swift/.build/release/sensenova-cli
B=/Volumes/Satechi/Development/AgentBridge/BridgeCore/.build/release/bridge; PUB=/Volumes/Satechi/Development/mlxengine-image/weights/publish
M=/Volumes/DEV_VOL1/Models; U15B=$(ls -d $M/models--mlx-community--SenseNova-U1.5-8B-MoT-8bit/snapshots/*/ 2>/dev/null | head -1); [ -z "$U15B" ] && U15B=$M/models--mlx-community--SenseNova-U1.5-8B-MoT-8bit
mkdir -p "$W/seeds"
$B gpu announce --who mlx-image:sensenova-u16-diff -- "$CLI" --diff-artifacts $PUB/SenseNova-U1.6-8B-MoT-8bit --diff-artifacts $PUB/SenseNova-U1.6-8B-MoT-8step-8bit > "$W/logs/_diff.log" 2>&1; tail -3 "$W/logs/_diff.log" | head -2
for seed in 7 1234; do for t in "u15|$U15B" "u16|$PUB/SenseNova-U1.6-8B-MoT-8bit"; do n=${t%%|*}; p=${t#*|}
  grep -E "^(poster|fullbody)\|" "$W/prompts.txt" | while IFS='|' read -r name prompt; do
    $B gpu announce --who mlx-image:sensenova-u16-smoke -- "$CLI" --weights "$p" --prompt "$prompt" --steps 50 --cfg 4 --seed $seed --width 1024 --height 1024 --out "$W/seeds/$n-base50__${name}_s$seed.npy" > "$W/logs/seed-$n-$name-$seed.log" 2>&1; echo "$n $name s$seed exit=$? $(grep total "$W/logs/seed-$n-$name-$seed.log")"
  done; done; done
echo SEEDS_DONE
