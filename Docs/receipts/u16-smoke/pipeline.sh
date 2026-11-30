#!/bin/sh
W=$(cd "$(dirname "$0")" && pwd); CLI=/Volumes/Satechi/Development/mlxengine-image/PROD/sensenova-u1-swift/.build/release/sensenova-cli
B=/Volumes/Satechi/Development/AgentBridge/BridgeCore/.build/release/bridge
M=/Volumes/DEV_VOL1/Models
BASE=$M/models--sensenova--SenseNova-U1.6-8B-MoT/snapshots/8f582699bac7f1e5362df2a776397d0e1a963b6c
LORA=$M/models--sensenova--SenseNova-U1.6-8B-MoT-LoRAs/snapshots/3f955cc2e3ed9077f38844ae3b9ec5fedda5d660
PUB=/Volumes/Satechi/Development/mlxengine-image/weights/publish
U15=$M/models--mlx-community--SenseNova-U1.5-8B-MoT-8step-v2-8bit
# 1. wait for the base download
while ! grep -q BASE_EXIT $M/u16-download-base.log; do sleep 20; done
grep BASE_EXIT $M/u16-download-base.log
ls -L $BASE/model-0000*-of-00008.safetensors | wc -l
# wait for the U1.5 baseline renders to finish (one model at a time)
while pgrep -f "render.sh u15-8step-v2-8bit" >/dev/null; do sleep 10; done
A="$B gpu announce --who mlx-image:sensenova-u16-smoke --"
# 2. convert
conv() { # name lora-or-none
  [ -f "$PUB/$1/model.safetensors.index.json" ] && return
  if [ "$2" = none ]; then $A "$CLI" --weights "$BASE" --quant 8 --convert "$PUB/$1" > "$W/logs/_convert_$1.log" 2>&1
  else $A "$CLI" --weights "$BASE" --lora "$2" --quant 8 --convert "$PUB/$1" > "$W/logs/_convert_$1.log" 2>&1; fi
  echo "convert $1 exit=$?"; tail -2 "$W/logs/_convert_$1.log"
}
conv SenseNova-U1.6-8B-MoT-8step-8bit $LORA/SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors
conv SenseNova-U1.6-8B-MoT-4step-8bit $LORA/SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors
conv SenseNova-U1.6-8B-MoT-8bit none
# 3. renders
$A "$W/render.sh" u16-8step-8bit $PUB/SenseNova-U1.6-8B-MoT-8step-8bit 8 1
$A "$W/render.sh" u16-4step-8bit $PUB/SenseNova-U1.6-8B-MoT-4step-8bit 4 1
$A "$W/render.sh" u16-base50-8bit $PUB/SenseNova-U1.6-8B-MoT-8bit 50 4 portrait poster fullbody
U15B=$(ls -d $M/models--mlx-community--SenseNova-U1.5-8B-MoT-8bit/snapshots/*/ 2>/dev/null | head -1); [ -z "$U15B" ] && U15B=$M/models--mlx-community--SenseNova-U1.5-8B-MoT-8bit
$A "$W/render.sh" u15-base50-8bit "$U15B" 50 4 portrait poster fullbody
# 4. edit + VQA on the same source (U1.5 portrait render)
"$W/venv/bin/python" -I - "$W" <<'PY'
import sys, numpy as np
from PIL import Image
w=sys.argv[1]; a=np.squeeze(np.load(f"{w}/out/u15-8step-v2-8bit__portrait.npy")).astype("float32")
if a.shape[0] in (3,4): a=a.transpose(1,2,0)
Image.fromarray((np.clip(a*0.5+0.5,0,1)*255).round().astype("uint8")).save(f"{w}/out/_edit_src.png")
PY
for t in "u15|$U15" "u16|$PUB/SenseNova-U1.6-8B-MoT-8step-8bit"; do n=${t%%|*}; p=${t#*|}
  $A "$CLI" --weights "$p" --edit-image "$W/out/_edit_src.png" --prompt "Give him a red knitted scarf. Keep everything else the same." --steps 8 --cfg 1 --seed 42 --width 1024 --height 1024 --out "$W/out/edit-$n-8step__scarf.npy" > "$W/logs/edit-$n.log" 2>&1; echo "edit $n exit=$?"; grep total "$W/logs/edit-$n.log"
  $A "$CLI" --weights "$p" --edit-image "$W/out/_edit_src.png" --vqa "Describe this image in two sentences." > "$W/logs/vqa-$n.log" 2>&1; echo "vqa $n exit=$?"
done
echo PIPELINE_DONE
