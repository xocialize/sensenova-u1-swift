#!/bin/sh
W=$(cd "$(dirname "$0")" && pwd); CLI=/Volumes/Satechi/Development/mlxengine-image/PROD/sensenova-u1-swift/.build/release/sensenova-cli
B=/Volumes/Satechi/Development/AgentBridge/BridgeCore/.build/release/bridge; M=/Volumes/DEV_VOL1/Models
BASE=$M/models--sensenova--SenseNova-U1.6-8B-MoT/snapshots/8f582699bac7f1e5362df2a776397d0e1a963b6c
LORA=$M/models--sensenova--SenseNova-U1.6-8B-MoT-LoRAs/snapshots/3f955cc2e3ed9077f38844ae3b9ec5fedda5d660
PUB=/Volumes/Satechi/Development/mlxengine-image/weights/publish; REL=$PUB/u16-release; mkdir -p "$REL"
A="$B gpu announce --who mlx-image:sensenova-u16-build --"
for s in 8step 4step; do for q in 8 4; do n=SenseNova-U1.6-8B-MoT-$s-${q}bit
  [ -f "$REL/$n/model.safetensors.index.json" ] || { $A "$CLI" --weights "$BASE" --lora "$LORA/SenseNova-U1.6-8B-MoT-LoRA-$s-v1.0.safetensors" --quant $q --convert "$REL/$n" > "$W/logs/_build_$n.log" 2>&1; echo "build $n exit=$? $(tail -1 "$W/logs/_build_$n.log")"; }
done; done
for s in 8step 4step; do n=SenseNova-U1.6-8B-MoT-$s-8bit
  "$CLI" --diff-artifacts "$PUB/$n" --diff-artifacts "$REL/$n" > "$W/logs/_repro_$n.log" 2>&1; echo "repro $n exit=$? $(grep -E 'IDENTICAL|DIFFERENCE' "$W/logs/_repro_$n.log")"
done
ls -la "$REL"/*/ | grep -c -- "->" ; echo BUILD_DONE
