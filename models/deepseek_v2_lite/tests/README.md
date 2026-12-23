# Tests

All from the repository root. Simulator: SDK 2.10.1 on PATH (`cslc`, `cs_python`), **one memcpy channel** (several crash the simulator at these sizes). `M=models/deepseek_v2_lite`.

## What each test shows

| Test | Where | Shows | Cannot show |
|---|---|---|---|
| `test_pool.py` | simulator, pool alone | cache, softmax and band PEs bit-exact against `ref/pool_engine.py`, going back, several chunks | what a region does to it |
| `test_region.py` | simulator, CS-3 | a region with its pool against `ref/region_engine.py`: h, sums, packets, router ids, stored latents | the closed loop |
| `test_loop.py` | simulator | one region in the closed token loop, conversations, checkpoint | the hand-offs |
| `test_wafer.py` | simulator | four regions in a ring: plain, parts of a prompt, going back, right and wrong guesses, guesses switched off (`--cases`) | pages with more than 2 slots |
| `check_wafer.py`, `framework/tools/mini_link.py` | no simulator | every hand-off path; memory of all program classes at production size | behaviour |
| `check_engine.py`, `gate.py` | torch | emulator and the wafer's tokens against the exact model | |
| `check_pack.py` | torch, the checkpoint | the packer's int8cb codes, scales and factors against `ref/formats.int8cb`, and the cells' words decoded as `csl/cell.csl` decodes them (69 matrices of layers 0, 1, 13, 26) | |
| `gate.py --dev mps` (or `cuda`) | torch, a GPU | the same, all texts together, one layer after the other (`ref/reader.py`): 31 texts up to 64,000 tokens in 50 minutes, one of 130,000 in 73 (Apple M4, weights on a network share, up to 8.2 GB of memory) | |
| `run_wafer.py` | CS-3 | the whole model: tokens, speed, plain against guesses from one checkpoint | |
| `check_service.py` | no hardware (`--stub`), or a running service | the API, turns that find the earlier ones on the chip, a client that leaves, refused requests, the launcher | the wafer |
| `check_chat.py` | transformers 4.x | the chat format against the checkpoint's template (transformers 5.6.2 reads this checkpoint's tokenizer as another one and fails every prompt) | |
| `accept_on_cs3.py`, `accept_service.sh` | CS-3 | the service from start to stop: three chats and `check_service.py` against the running server | |

## Without hardware

```
sh $M/tools/build.sh                                                                  # the production program, its routes, its identity (a minute)
sh $M/tools/build.sh --link                                                           # also the link check of all 505 program classes (cslc, about 15 minutes)
python $M/tests/check_service.py --model MODEL --transcripts DIR                      # numpy; DIR: *.json with "generated" ids, e.g. experiments/E1-numerics transcripts
python framework/tests/check_bpe.py --tokenizer MODEL/tokenizer.json                  # the plain-Python tokenizer against `tokenizers`
python3 -m framework.accept.check $M/evidence/walk-5d19299/tokens.json --tokenizer MODEL/tokenizer.json --context 130000
```

## Required when a pool program changes

A step alone is not enough: what a step leaves behind shows only in the next one ([lessons](../docs/lessons.md), 1 and 2).

```
P="--R 2 --NL 2 --channels 1 --compile"
python3 $M/gen/pool.py $P --segs 0:1:4:33:2,0:2:0:37:20 --out build/p22                 # up to 22 slots per page
cs_python $M/tests/test_pool.py --dir build/p22 --t0 0,40,200 --steps 2 --junk          # one chunk, going back
cs_python $M/tests/test_pool.py --dir build/p22 --t0 362 --steps 3                      # consecutive positions with two chunks
cs_python $M/tests/test_pool.py --dir build/p22 --t0 357 --steps 2 --junk               # going back over the border from 7 to 6 slots
python3 $M/gen/pool.py $P --segs 0:1:4:33:2,0:2:0:37:40 --out build/p42
cs_python $M/tests/test_pool.py --dir build/p42 --t0 2800 --steps 3 --junk              # three chunks
```

## Region, loop, ring

```
S="--nl 2 --nr 1 --margin 2 --R 2 --segs 0:1:4:33:2,0:2:0:37:20"
python $M/tests/make_inputs.py --model MODEL --W 32 --H 8 --blocks amam --layer0 1 --nl 2 --nr 1 --out build/am.pkl                 # (torch)
sh $M/tools/sim_build.sh region am --W 32 --H 8 --blocks amam $S --channels 1
cs_python $M/tests/test_region.py --dir build/am --inputs build/am.pkl --t0 0,40,361 --passes 3

python $M/tests/make_inputs.py --model MODEL --W 32 --H 8 --blocks eamamh --nl 2 --nr 1 --vocab 630 --out build/loop.pkl
sh $M/tools/sim_build.sh region loop --W 32 --H 8 --blocks eamamh --vc 20 $S --channels 1
cs_python $M/tests/test_loop.py --dir build/loop --inputs build/loop.pkl --prompt 5,17,90,3 --new 5 --back

python $M/tests/make_inputs.py --model MODEL --W 32 --H 8 --blocks eam,am,am,amh --nl 2 --nr 1 --vocab 630 --out build/ring.pkl
sh $M/tools/sim_build.sh wafer ring --W 32 --H 8 --blocks eam,am,am,amh --vc 20 $S --look 5:64 --channels 1                          # also with --no-prof
cs_python $M/tests/test_wafer.py --dir build/ring --inputs build/ring.pkl --prompt 5,17,200,3,9 --new 6 --cases plain,parts,back,right,wrong,modes --poll 5
```

A loop or ring simulation takes 10 to 45 minutes, a pool case 1 to 3.
