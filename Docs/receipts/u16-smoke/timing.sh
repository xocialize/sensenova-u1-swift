#!/bin/sh
W=$(cd "$(dirname "$0")" && pwd); CLI=/Volumes/Satechi/Development/mlxengine-image/PROD/sensenova-u1-swift/.build/release/sensenova-cli
REL=/Volumes/Satechi/Development/mlxengine-image/weights/publish/u16-release
P="A cinematic mountain lake at sunrise, realistic photography."
for t in 8step-8bit 8step-4bit 4step-8bit 4step-4bit; do s=${t%%step*}
  for run in 1 2 3; do "$CLI" --weights $REL/SenseNova-U1.6-8B-MoT-$t --prompt "$P" --steps $s --cfg 1 --seed 42 --width 1024 --height 1024 --out "$W/gate/_t.npy" 2>&1 | grep -E "total|peak|resident" | tr '\n' ' '; echo " <- $t 1024 run$run"; done
  for run in 1 2; do "$CLI" --weights $REL/SenseNova-U1.6-8B-MoT-$t --prompt "$P" --steps $s --cfg 1 --seed 42 --width 2048 --height 2048 --out "$W/gate/_t.npy" 2>&1 | grep -E "total|peak" | tr '\n' ' '; echo " <- $t 2048 run$run"; done
done
