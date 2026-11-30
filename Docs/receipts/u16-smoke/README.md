# SenseNova-U1.6 smoke test and A/B against U1.5 — 2026-11-29

Does `sensenova-u1-swift` (v0.7.0; release binary built 2026-11-13 09:42 from the tree committed
three minutes later as c84e18a, the last source change before HEAD 52ab736) take U1.6 unchanged, and how
do its distilled adapters compare with `U1.5 8step-v2-8bit`? One seed (42), 1024², 8-bit artifacts,
Mac Studio M5 Max 128 GB. **The GPU was shared with five other announced tenants for the whole run
(`gpu_quiet=no`), so the times in `timings-contended.txt` are not clean numbers.**

## Sources

- Base: `sensenova/SenseNova-U1.6-8B-MoT` @ `8f582699` (8 shards, bf16, 35 GB). `config.json` equals
  U1.5's; the weight index has the same 1,116 keys.
- Adapters: `sensenova/SenseNova-U1.6-8B-MoT-LoRAs` @ `3f955cc2`:
  8-step sha256 `b93018ce…f2eb9`, 4-step sha256 `81bb35c2…3343d`. Both have the U1.5 V2 adapter's
  exact layout (882 tensors, 294 gen-stream projections, rank 128, alpha 8.0).
- Artifacts: `sensenova-cli --weights <base> [--lora <adapter>] --quant 8 --convert`, 19.9 GB each
  (`U1.6-8step-8bit`, `U1.6-4step-8bit`, `U1.6-8bit`), in `mlxengine-image/weights/publish/`.
  Not published.

## What worked

- Load, LoRA merge, int8 quantization and `--convert` ran with no code change.
- T2I on all three artifacts, an 8-step edit and VQA all ran; every output is finite.
- Peak memory matches U1.5 (19.6–19.7 GB at 1024²).

## What broke

- `--convert` from an HF cache snapshot copies the tokenizer files as relative symlinks, which dangle
  in the output directory, and writes no `tokenizer.json` (upstream ships none). Every render on the
  fresh artifacts died with `configurationMissing("tokenizer.json")`. Repaired by hand: real copies
  of the five tokenizer files plus U1.5's generated `tokenizer.json`. That is valid because U1.6's
  `vocab.json`, `merges.txt`, `added_tokens.json`, `tokenizer_config.json` and
  `special_tokens_map.json` are byte-identical to U1.5's.

## Results (`metrics.txt`, `sheet_<prompt>.jpg`)

Sheet columns: U1.5 8step-v2 | U1.6 8step | U1.6 4step | U1.5 base-50 | U1.6 base-50 (the last two
on portrait, poster and fullbody only). `sheet_scarf.jpg`: U1.5 edit | U1.6 edit.

- **U1.6 8-step vs U1.5 8step-v2** (8 prompts): a different draw, not a re-tone (cos 0.28–0.92).
  Mean saturation +0.07, luminance −0.06, contrast and p99 gradient flat.
- **Infographic:** U1.5 prints every step label twice; U1.6 8-step prints each once (one misplaced
  "ml"); U1.6 4-step is fully correct.
- **Poster:** U1.5 is clean ("BLUE HOUR / JAZZ"). U1.6 8-step draws a stray line sketch across the
  type; U1.6 4-step adds red smears and a garbled word. U1.6 is worse here.
- **Portrait, fashion, illustration:** U1.6 is softer and more photographic on the portrait, close to
  U1.5 on the fashion prompt, and looser and more painterly on the watercolour.
- **Full-body dancer:** both U1.6 distilled tiers give a clean figure but a standing pose, not the
  leap asked for; U1.5 gives the leap.
- **4-step vs 8-step (U1.6):** same composition (cos 0.86–0.96 outside the infographic), p99
  gradient −0.056 (softer), contrast −0.016. Half the forwards.
- **Base, 50 steps, cfg 4, int8:** U1.6 fails two of three: the poster's title is fragmented and
  doubled, and the dancer has a third leg. U1.5's base draws a clean title on a white ground (its
  small subtitle is garbled) and a correct dancer. Int8 only: bf16 not checked.
- **Base re-check at seeds 7 and 1234** (`seeds_poster.jpg`, `seeds_fullbody.jpg`; columns are
  U1.5 | U1.6 for seeds 42, 7, 1234): U1.5's poster title is clean at all three seeds. U1.6's is
  clean at one (seed 7), fragmented at 42 and reads "BLUE HOUR JOUR" with garbled small type at
  1234. The dancer's third leg is seed 42 only: U1.6 is correct at 7 and 1234, U1.5 at all three.
- **Edit (red scarf, 8 steps):** both apply it and hold the subject (cos 0.968 between them); both
  re-render the source sharper, the known behaviour.
- **VQA:** both answers are accurate; U1.6's is longer and differently worded (`vqa.txt`), so the
  understanding stream is not U1.5's.

## Artifact diff

`U1.6-8bit` against `U1.6-8step-8bit`, compared byte by byte (`adiff.py`): 2,292 tensors, 701 differ, all in
the generation stream: all 294 projection weights, 207 of their `scales` and 200 of their `biases` (a
group's scale and bias only move when the merge changes that group's min or max). No tensor outside the
generation stream differs, so the distill tiers' understanding stream is the U1.6 base's.

## Publish gates (2026-11-29, AB-T-0730)

Four artifacts rebuilt with the fixed converter (`u1.6-{8step,4step}-{8bit,4bit}`); the two 8-bit ones
are byte-identical (`--diff-artifacts`) to the hand-repaired ones the A/B above used, and re-rendering
all eight prompts reproduces the A/B renders exactly (cos 1.00000).

Against the bf16 merge-at-load render (base + adapter, no quantization), seed 42, 1024²:

| prompt | 8-step int8 | 8-step int4 | 4-step int8 | 4-step int4 |
|---|---|---|---|---|
| lake | 0.9979 / 34.5 dB | 0.9853 / 26.1 dB | 0.9987 / 36.8 dB | 0.9801 / 25.2 dB |
| portrait | 0.9998 / 45.2 dB | 0.9908 / 27.8 dB | 0.9998 / 44.0 dB | 0.9910 / 28.3 dB |
| infographic | 0.9502 / 18.3 dB | 0.7572 / 11.4 dB | 0.8838 / 15.0 dB | 0.7202 / 11.2 dB |
| poster | 0.7108 / 12.7 dB | 0.4241 / 9.5 dB | 0.7589 / 13.7 dB | 0.4757 / 10.5 dB |

The two text prompts are unstable draws at every precision (`parity_poster.jpg`, `parity_infographic.jpg`:
rows 8-step / 4-step, columns bf16 | int8 | int4). The poster's stray marks and garbled small type are in
the bf16 merge too, so they are the adapter's, not the quantization's. The infographic's labels are right
at every precision. `quant_8step.jpg` / `quant_4step.jpg`: int8 over int4, all eight prompts.

Memory (MLX allocator): int8 18,951 MB resident, peak 19,644 MB at 1024² and 20,092 MB at 2048²; int4
11,223 / 11,932 / 12,364 MB.

Timing, `bridge gpu run`, two runs (`timing.sh`: three 1024² and two 2048² renders per tier, lake prompt):

- Run 1 (`timings-publish-run1.txt`): quiet at start, two tenants announced 19 s
  and 40 s in. Only `8step-8bit` (3.4 s x3, then 14.2 s / 24.2 s) preceded the contention; discard the rest.
- Run 2 (`timings-publish-run2.txt`), started only once the GPU was quiet; one
  tenant announced itself during the run, so it is also stamped `gpu_quiet=no`, but every repeat agrees:

| tier | 1024² | 2048² |
|---|---|---|
| 8step-8bit | 3.4 / 3.4 / 3.3 s | 14.0 / 13.9 s |
| 8step-4bit | 3.2 / 3.3 / 3.1 s | 13.7 / 13.7 s |
| 4step-8bit | 1.8 / 1.8 / 1.7 s | 7.0 / 7.0 s |
| 4step-4bit | 1.7 / 1.7 / 1.7 s | 6.9 / 7.3 s |

Published 2026-11-29 to `mlx-community/SenseNova-U1.6-8B-MoT-{8step,4step}-{8bit,4bit}` (commits 50a221a,
263b1fe, c74a312, 0cf7778). Every uploaded shard's sha256 matches the local file; `4step-4bit` was
downloaded fresh and its seed-42 lake render is identical to the local one (max abs diff 0.0). Adapters
mirrored at `xocialize/SenseNova-U1.6-8B-MoT-LoRAs` (f09b209).

## Through the package (`LiveU16Tests`, `SENSENOVA_LIVE_U16=1`)

All four tiers through `SenseNovaU1Package` with no steps or guidance given: T2I ran at the tier's default
(8 or 4 steps), the scarf edit returned 1024² and the VQA answer was grounded. `live_edits.jpg`: source |
8step-8bit | 8step-4bit | 4step-8bit | 4step-4bit. The 4-step edits apply the scarf and hold the subject
as the 8-step ones do. The two int8 tiers gave the same VQA answer word for word, as did the two int4
tiers (the adapters leave the understanding stream alone; the quantization does not).

## Not covered

A timing run with no announced tenant, 2048² quality, multi-reference edits, the 16 GB fill window,
the pose adapter on U1.6, self-correction (needs an interleaved-generation entry point the port lacks),
and any comparison with the PyTorch reference.
