#!/bin/sh
W=$(cd "$(dirname "$0")" && pwd); CLI=/Volumes/Satechi/Development/mlxengine-image/PROD/sensenova-u1-swift/.build/release/sensenova-cli
B=/Volumes/Satechi/Development/AgentBridge/BridgeCore/.build/release/bridge; M=/Volumes/DEV_VOL1/Models
BASE=$M/models--sensenova--SenseNova-U1.6-8B-MoT/snapshots/8f582699bac7f1e5362df2a776397d0e1a963b6c
LORA=$M/models--sensenova--SenseNova-U1.6-8B-MoT-LoRAs/snapshots/3f955cc2e3ed9077f38844ae3b9ec5fedda5d660
REL=/Volumes/Satechi/Development/mlxengine-image/weights/publish/u16-release
A="$B gpu announce --who mlx-image:sensenova-u16-gates --"
r() { # tag weights steps extra... ; names from $NAMES
  tag=$1; wt=$2; st=$3; shift 3
  grep -E "^($NAMES)\|" "$W/prompts.txt" | while IFS='|' read -r name prompt; do
    [ -f "$W/gate/${tag}__$name.npy" ] && continue
    $A "$CLI" --weights "$wt" "$@" --prompt "$prompt" --steps $st --cfg 1 --seed 42 --width 1024 --height 1024 --out "$W/gate/${tag}__$name.npy" > "$W/logs/gate-${tag}__$name.log" 2>&1 || echo "FAIL $tag $name"
    echo "$tag $name $(grep total "$W/logs/gate-${tag}__$name.log")"
  done
}
for s in 8 4; do
  NAMES="lake|poster|infographic|portrait"
  r u16-${s}step-bf16 "$BASE" $s --lora "$LORA/SenseNova-U1.6-8B-MoT-LoRA-${s}step-v1.0.safetensors"
  NAMES="lake|portrait|poster|product|illustration|fullbody|infographic|fashion"
  r u16-${s}step-8bit $REL/SenseNova-U1.6-8B-MoT-${s}step-8bit $s
  r u16-${s}step-4bit $REL/SenseNova-U1.6-8B-MoT-${s}step-4bit $s
done
echo QUALITY_DONE
$B gpu run --who mlx-image:sensenova-u16-timing --quiet-wait 2400 --report "$W/gate/gpu-report.json" -- "$W/timing.sh"
echo "timing exit=$?"; cat "$W/gate/gpu-report.json"; echo; echo GATES_DONE
