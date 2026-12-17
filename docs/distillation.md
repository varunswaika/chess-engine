# Distillation from Stockfish

## Hypothesis

At the start of this experiment the best evaluation was the scale-270 residual `CRES`
network (width 64) in `engine/nets/net-64-residual.bin`, measuring about 2980 on Stockfish
19's limited `UCI_Elo` scale. It was trained on about 82 million self-play positions with the target
`lambda * result + (1 - lambda) * sigmoid(score / scale)`: a sparse game result and this
engine's own shallow search score.

A compact network trained on that target has to average noisy outcomes and its own earlier
evaluation errors. Stockfish 19 carries a much stronger static NNUE evaluation. Its
side-to-move centipawn score gives a dense, low-variance positional target

```
p = sigmoid(sf_cp / scale)
```

on every position instead of one game result every 30-100 moves. Distilling that target into
the same width-64 residual network, with the hand-written evaluation as a fixed logit prior,
should improve held-out Brier score and rank correlation against Stockfish without increasing
inference cost.

## Sources

- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network.
  arXiv:1503.02531. <https://arxiv.org/abs/1503.02531>
- Silver, D. et al. (2017). Mastering the game of Go without human knowledge. Nature 550,
  354-359. <https://doi.org/10.1038/nature24270>
- Silver, D. et al. (2018). A general reinforcement learning algorithm that masters chess,
  shogi, and Go through self-play. Science 362, 1140-1144.
  <https://doi.org/10.1126/science.aar6404>
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly
  Weather Review 78(1), 1-3.
  <https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2>
- Stockfish NNUE documentation and data pipeline:
  <https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html>
  and <https://github.com/official-stockfish/Stockfish>
- Stockfish WDL scaling: <https://github.com/official-stockfish/WDL_model>
- Nasu, Y. (2018). Efficiently Updatable Neural-Network-based Evaluation Functions for
  Computer Shogi. <https://github.com/asdfjkl/nnue/blob/main/nnue_en.pdf>
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR; arXiv:1512.03385.
  <https://arxiv.org/abs/1512.03385>
- Kingma, D., Ba, J. (2015). Adam: A Method for Stochastic Optimization. arXiv:1412.6980.
  <https://arxiv.org/abs/1412.6980>
- bullet format and saving notes: <https://github.com/jw1912/bullet/tree/main/docs>

The target and loss follow `train.rs`: squared error (Brier score) between the predicted
probability and `sigmoid(score / scale)`, with the same Adam optimiser, sparse first-layer
updates, quantisation (`QA=255`, `QB=64`) and `CRES` header. Residual training after He et al.
keeps the hand-written evaluation as the prior and learns a logit correction.

## Labelling

`engine/src/bin/sflabel.rs` feeds positions from the existing corpus to Stockfish 19. It reads
the same files as `train`: 32-byte bulletformat `.bin` records or `FEN;score;result` lines.
Each worker owns one persistent Stockfish process, so there is no spawn per position, and
sets `Threads=1`. Options:

- `--method eval` (default): sends `position fen ...` and `eval`, parses the white-relative
  `Final evaluation` line and converts it to the side to move. Stockfish's table output is
  consumed until that line; `none (in check)` is skipped.
- `--method depth --depth D`: sends `go depth D` and reads the last `info ... score cp` before
  `bestmove` (side-to-move relative).
- `--method nodes --nodes N`: the same with `go nodes N`.
- `--workers N`, `--stride N`, `--offset R`, `--max-positions N`, `--score-cap CP` (default
  3000). `--stride`/`--offset` select positions by zero-based stream index across the files
  in argument order, which makes a fixed training sample and a disjoint validation slice.
  Extreme labels are clipped to `[-CP, +CP]`.

Output is one 32-byte bulletformat record per labelled position. The board is turned so the
side to move is White as usual; the score field is replaced by the Stockfish side-to-move
centipawn label and the original result field is kept for optional blending. If input is
text, the label record is packed in the same orientation.

### Throughput and choice of static evaluation

Measured on 20,000 records from the corpus, one Stockfish 19 process per worker, with
`nice -n 15` and one thread per process:

| Method command  | Workers | Positions/s |
| --------------- | ------: | ----------: |
| `eval` (static) |       1 |      10,145 |
| `eval` (static) |       2 |      19,319 |
| `go depth 1`    |       2 |      11,100 |
| `go nodes 1`    |       2 |      13,308 |
| `go nodes 1000` |       2 |       2,231 |

Larger runs varied with machine load: 408,195 labels over the whole corpus took 14.49 s
(28,176/s), 51,025 validation labels took 2.78 s (18,333/s), and 2,040,972 labels took
69.37 s (29,423/s), all with 2 workers and `nice -n 15`.

Quality check on a fixed sample: static `eval` versus `go depth 1` over 2,000 positions had
Pearson correlation 0.9202, mean absolute difference 89.3 cp and RMSE 189.2 cp. Static `eval`
versus `go nodes 1000` over 500 positions had correlation 0.9736, MAE 70.4 cp and RMSE
104.0 cp, while `go depth 1` versus `go nodes 1000` had correlation 0.9219, MAE 90.8 cp and
RMSE 188.4 cp.

Static `eval` is chosen: it is about 1.7x faster than `go depth 1` and 8.7x faster than
`go nodes 1000` at 2 workers, it is the evaluation function itself rather than a search
score that mixes in tactics and horizon effects, and it does not depend on castling or
en-passant rights that bulletformat records do not store. `go depth 1` is also less
correlated with deeper `go nodes 1000` than static `eval` is.

## Trainer support

`train` keeps its existing behaviour by default. New options:

- `--target distill` (or `--sf-labels`): the score field is a Stockfish label from `sflabel`.
  The default `--lambda` becomes 0, so the target is the pure `sigmoid(sf_cp / scale)`.
  `--lambda F` blends it with the preserved game result using the existing formula
  `F * result + (1 - F) * sigmoid(sf_cp / scale)`.
- `--valid-data FILE [FILE ...]`: fixed held-out files, never added to the training order,
  used for held-out loss and all baselines. This is separate from `--valid` (random split of
  `--data`).
- `--baseline FILE` (repeatable): loads an existing `CNN1`/`CRES` network, runs it through
  the engine's header mode/alpha (`net.combine(net_cp, hand)`), and prints its held-out Brier
  loss on the same validation indices and target, the standard deviation of its predicted
  centipawn score, and Pearson correlation with the raw score field.
- Distill runs also print `hand baseline held out` even in replace mode, and each epoch
  prints the candidate's held-out predicted-score standard deviation and correlation. The
  predicted score is `logit * scale` (equivalent to the engine's combined score in cp).

All existing modes work with the new target: `--mode replace` writes `CNN1`, and
`--mode residual`/`--mode blend` write `CRES`. Widths 64, 128, 256 and 512 are supported by
both `train.rs` and `nnue.rs` (the engine reads any width from 1 to 512 from the file
header); wider files load in the engine by header width. The engine has compile-time fixed
loops for widths 64, 128, 256 and 512 and runtime-dispatched AVX2 kernels for those widths
with an exact scalar fallback, after Stockfish's NNUE SIMD layers
(`src/nnue/layers/affine_transform.h`, `src/nnue/nnue_feature_transformer.h`) and
`std::arch::is_x86_feature_detected!` runtime detection.

## Reproduction

Build with the usual limits:

```
CARGO_BUILD_JOBS=2 nice -n 15 cargo build --release --manifest-path engine/Cargo.toml
```

Corpus file order used for the fixed samples (all 12 raw5k text files, then the binary shards):

```
DATA="$HOME/.cache/chess-engine/data"
SF="$HOME/.cache/chess-engine/tools/stockfish"
files=()
for i in $(seq 0 11); do files+=("$DATA/raw5k/pos.$i"); done
for i in $(seq 0 11); do files+=("$DATA/uho5k/pos.$i.bin"); done
for i in $(seq 0 11); do files+=("$DATA/net64-5k/pos.$i.bin"); done
for i in $(seq 0 7); do files+=("$DATA/residual64-5k/pos.$i.bin"); done
for i in $(seq 0 7); do files+=("$DATA/residual64-5k-more/pos.$i.bin"); done
for i in $(seq 0 11); do files+=("$DATA/residual64-5k-100m/pos.$i.bin"); done
```

Fixed validation slice (indices `1 mod 1600`, disjoint from both training slices below):

```
nice -n 15 engine/target/release/sflabel --stockfish "$SF" --method eval \
  --workers 2 --stride 1600 --offset 1 \
  --out /var/tmp/chess-work/distill-data/valid-sf.bin --data "${files[@]}"
```

Pilot training slice (indices `0 mod 200`, 408,195 positions):

```
nice -n 15 engine/target/release/sflabel --stockfish "$SF" --method eval \
  --workers 2 --stride 200 --offset 0 \
  --out /var/tmp/chess-work/distill-data/train-408k-sf.bin --data "${files[@]}"
```

Scaled slice (indices `0 mod 40`, 2,040,972 positions, a superset of the pilot slice):

```
nice -n 15 engine/target/release/sflabel --stockfish "$SF" --method eval \
  --workers 2 --stride 40 --offset 0 \
  --out /var/tmp/chess-work/distill-data/train-2m-sf.bin --data "${files[@]}"
```

Pilot residual width-64 run:

```
nice -n 15 engine/target/release/train \
  --data /var/tmp/chess-work/distill-data/train-408k-sf.bin \
  --valid-data /var/tmp/chess-work/distill-data/valid-sf.bin \
  --out /var/tmp/chess-work/nets/distill/pilot-residual64-408k.bin \
  --checkpoint /var/tmp/chess-work/nets/distill/pilot-residual64-408k.best.bin \
  --target distill --lambda 0 --mode residual --alpha 1.0 --hidden 64 --scale 400 \
  --epochs 30 --rate 0.001 --threads 2 --batch 4096 --valid 0 --schedule cosine --seed 1 \
  --baseline /var/tmp/chess-work/nets/nnue-residual/residual64-82m.best.bin \
  --baseline engine/nets/net-64-residual.bin
```

The 2M residual width-64 and width-128 runs use the same command with `--data ...train-2m-sf.bin`,
`--hidden 64` or `128`, and matching output names. The replace run uses `--mode replace
--hidden 64` with no residual alpha. Logs and networks are under
`/var/tmp/chess-work/nets/distill/` (not in git).

## Pilot and scaled results

Validation slice: 51,025 positions drawn from the corpus at indices `1 mod 1600`; the trainer
caps loss and baseline evaluation at 50,000 evenly spaced validation positions (`EVAL_CAP`),
so every row below uses the same 50,000 held-out positions and the same target
`sigmoid(sf_cp / 400)`. The validation raw Stockfish score has mean 11.3 cp, standard
deviation 339.1 cp, range -1248 to +1350 cp; target probability standard deviation is 0.1799.

| Network / baseline                            |         Training positions | Held-out Brier loss | Predicted score SD (cp) | Correlation with `sf_cp` |
| --------------------------------------------- | -------------------------: | ------------------: | ----------------------: | -----------------------: |
| Hand-written evaluation                       |                          - |            0.007616 |                       - |                        - |
| `residual64-82m.best.bin` (scale 400)         |            81.6M self-play |            0.008987 |                   621.4 |                   0.9006 |
| `engine/nets/net-64-residual.bin` (scale 270) |              82M self-play |            0.006535 |                   467.9 |                   0.8969 |
| Pilot residual width 64                       |   408,195 Stockfish labels |            0.004233 |                   332.1 |                   0.9179 |
| Residual width 64                             | 2,040,972 Stockfish labels |            0.003447 |                   339.4 |                   0.9309 |
| Replace width 64                              | 2,040,972 Stockfish labels |            0.003921 |                   337.1 |                   0.9210 |
| Residual width 128                            | 2,040,972 Stockfish labels |            0.003205 |                   342.8 |                   0.9340 |

The residual width-64 network's predicted score SD (339.4 cp) matches the validation target
SD (339.1 cp), and its Brier loss is 47% below the current scale-270 example network on this
target. Width 128 improves loss a further 7% over width 64 at twice the hidden width; the
replace network is worse than the residual one at the same width, so the hand-written prior
is useful. No SPRT or gauntlet was run in this branch; the existing test suite still passes
and the engine loads the new networks with `setoption name EvalFile value ...`, reporting
`network ... installed` and searching normally. Candidate files:

- `/var/tmp/chess-work/nets/distill/pilot-residual64-408k.best.bin`
- `/var/tmp/chess-work/nets/distill/distill-residual64-2m.best.bin`
- `/var/tmp/chess-work/nets/distill/distill-replace64-2m.best.bin`
- `/var/tmp/chess-work/nets/distill/distill-residual128-2m.best.bin`
- matching `.bin` final files and `.log` files in the same directory.

Load check with the engine:

```
printf 'uci\nsetoption name EvalFile value /var/tmp/chess-work/nets/distill/distill-residual64-2m.best.bin\nisready\nposition startpos\ngo depth 3\nquit\n' | engine/target/release/uci
```

The engine prints `network ... installed`, `readyok`, a depth-3 line and `bestmove`.

## Deeper search labels

Static `eval` distillation gave +132.3 +/- 24.2 Elo in SPRT for the 2M-label residual width-64
network, and full 81.6M static labels produced `distill-residual64-all` and
`distill-residual128-all` (held-out static-target Brier 0.002772 and 0.002367 in training
logs). To test whether deeper search labels add tactical signal beyond static evaluation,
`sflabel` was benchmarked with `--method depth` and `--method nodes` on 20,000 records from
the start of `train-2m-sf.bin`, using 2 workers, one Stockfish thread per worker and
`nice -n 19` (machine load around 15):

| Method          | Time (s) | Positions/s |
| --------------- | -------: | ----------: |
| static `eval`   |     1.31 |      15,264 |
| `go depth 1`    |     2.26 |       8,856 |
| `go depth 2`    |     2.97 |       6,739 |
| `go depth 3`    |     4.29 |       4,664 |
| `go depth 4`    |     6.18 |       3,237 |
| `go nodes 100`  |     2.80 |       7,146 |
| `go nodes 200`  |     3.69 |       5,416 |
| `go nodes 500`  |     6.51 |       3,070 |
| `go nodes 1000` |    10.55 |       1,895 |

Quality was measured on a fixed 4,000-record validation sample: every 12th record of
`valid-sf.bin` (`--stride 12`), labelled by each mode and compared with static `eval` and
with the deeper `go nodes 1000` scores:

| Method          | vs static corr | MAE (cp) | RMSE (cp) | vs nodes 1000 corr | MAE (cp) | RMSE (cp) |
| --------------- | -------------: | -------: | --------: | -----------------: | -------: | --------: |
| `go depth 1`    |         0.8888 |     77.9 |     177.3 |             0.8720 |     84.9 |     193.6 |
| `go depth 2`    |         0.9763 |     53.0 |      81.4 |             0.9555 |     57.7 |     113.4 |
| `go depth 3`    |         0.9747 |     50.1 |      80.0 |             0.9628 |     46.1 |     100.9 |
| `go depth 4`    |         0.9742 |     49.1 |      78.2 |             0.9666 |     38.8 |      93.8 |
| `go nodes 100`  |         0.9611 |     60.9 |     101.1 |             0.9441 |     62.5 |     125.4 |
| `go nodes 200`  |         0.9743 |     52.3 |      80.8 |             0.9603 |     50.8 |     105.3 |
| `go nodes 500`  |         0.9721 |     50.9 |      82.1 |             0.9674 |     37.4 |      92.8 |
| `go nodes 1000` |         0.9495 |     55.6 |     114.6 |             1.0000 |      0.0 |       0.0 |

`go depth 4` was chosen: it has the closest agreement with deeper `go nodes 1000` among the
depth modes and slightly higher throughput than `go nodes 500` or `1000`. Labelling the
2,040,972-position training slice and the 51,025-position validation slice with `go depth 4`
at 2 workers/nice 19 took 920.74 s (2,217 positions/s) and 19.95 s (2,557 positions/s); the
larger run was slower than the 20,000-record benchmark because of machine load.

The deep labels were produced from the same position order as the static labels, so training
and validation positions match and stay disjoint:

```
nice -n 19 engine/target/release/sflabel --stockfish "$SF" --method depth --depth 4 \
  --workers 2 --out /var/tmp/chess-work/distill-data/valid-deep.bin \
  --data /var/tmp/chess-work/distill-data/valid-sf.bin
nice -n 19 engine/target/release/sflabel --stockfish "$SF" --method depth --depth 4 \
  --workers 2 --out /var/tmp/chess-work/distill-data/train-2m-deep.bin \
  --data /var/tmp/chess-work/distill-data/train-2m-sf.bin
```

Reading bulletformat inputs reconstructs boards without castling or en-passant rights; the
static target is unaffected, while depth-4 search labels see the same right-less board that
the trainer's 768-input feature set represents. The deep validation target has mean 15.1 cp,
standard deviation 351.5 cp, range -1366 to +3000 cp (three capped mate scores) and target
probability standard deviation 0.1852, compared with static-label mean 11.3 cp and SD 339.1
cp.

Training used the existing residual width-64 command with `--threads 2`, `nice -n 19`,
`--target distill --lambda 0 --mode residual --alpha 1.0 --scale 400 --epochs 30 --seed 1`,
taking 20-40 s per run including loading:

```
nice -n 19 engine/target/release/train \
  --data /var/tmp/chess-work/distill-data/train-2m-deep.bin \
  --valid-data /var/tmp/chess-work/distill-data/valid-deep.bin \
  --out /var/tmp/chess-work/nets/distill/distill-residual64-deep.bin \
  --checkpoint /var/tmp/chess-work/nets/distill/distill-residual64-deep.best.bin \
  --target distill --lambda 0 --mode residual --alpha 1.0 --hidden 64 --scale 400 \
  --epochs 30 --rate 0.001 --threads 2 --batch 4096 --valid 0 --schedule cosine --seed 1 \
  --baseline /var/tmp/chess-work/nets/distill/distill-residual64-all.best.bin \
  --baseline /var/tmp/chess-work/nets/distill/distill-residual128-all.best.bin
```

The width-128 run is the same with `--hidden 128`. The mixed run passes both
`train-2m-sf.bin` and `train-2m-deep.bin` to `--data` (equal weight, 4,132,969 loaded
positions) and writes `distill-residual64-deepmix.bin`. Held-out metrics below are for the
quantised best checkpoints loaded through `--baseline` on the same capped 50,000 positions of
each validation slice; training-log f32 losses can be slightly lower. Static and deep target
columns are evaluated on the same positions but are different targets, so compare networks
within a column rather than across columns.

| Network                               | Static-target loss | Static corr | Deep-target loss | Deep corr |
| ------------------------------------- | -----------------: | ----------: | ---------------: | --------: |
| Hand-written evaluation               |           0.007616 |           - |         0.008199 |         - |
| `distill-residual64-2m.best.bin`      |           0.003454 |      0.9308 |         0.004387 |    0.9208 |
| `distill-residual128-2m.best.bin`     |           0.003228 |      0.9337 |         0.004187 |    0.9236 |
| `distill-residual64-all.best.bin`     |           0.002780 |      0.9535 |         0.003781 |    0.9403 |
| `distill-residual128-all.best.bin`    |           0.002382 |      0.9597 |         0.003404 |    0.9461 |
| `distill-residual64-deep.best.bin`    |           0.005221 |      0.9224 |         0.006127 |    0.9169 |
| `distill-residual128-deep.best.bin`   |           0.004934 |      0.9266 |         0.005837 |    0.9206 |
| `distill-residual64-deepmix.best.bin` |           0.003754 |      0.9337 |         0.004676 |    0.9254 |

Pure depth-4 labels generalize worse than static labels on both targets with the same 2M
positions and 768 piece-square inputs; the best deep checkpoints come early (epochs 14 and 24) and show a much larger train-held-out gap than static runs, consistent with search tactics
being noisy or unavailable from static piece-square features. Mixing static and deep labels
helps over pure deep labels but remains worse than static labels alone on both targets. Based
on held-out Brier and correlation, the deep-label candidates are not worth SPRT testing
against `distill-residual64-all` as they stand. A deeper-label test would need substantially
more labels, a richer input feature set, or a blended teaching signal that preserves the
smooth static evaluation.

## Recommended full run

1. Label the full 81.6M-position corpus with static `eval` at 2 workers and `nice -n 15`:
   at 29k positions/s this is about 47 minutes and produces a 2.6 GB label file. Keep a fixed
   validation slice (the existing 51,025, or two disjoint slices for a tighter estimate) out
   of training and retain the same baselines for comparison.
2. Train residual width 64 and width 128 (and width 256 if inference cost allows) on the full
   labels with `--target distill --lambda 0 --mode residual --alpha 1.0 --scale 400`, 30
   epochs, cosine schedule, seed 1; compare held-out Brier loss, predicted SD and correlation
   against the current networks on the fixed validation slice.
3. Run short ablations on a 2M-5M label training slice: `--scale` 270 vs 400, `--score-cap`
   1500 vs 3000, and blended targets `--lambda` 0.05 or 0.1 to combine Stockfish evaluation
   with the preserved game result. Keep the validation target pure Stockfish when comparing
   networks; only the training target changes.
4. Broaden the state distribution if needed by generating positions with `datagen` using
   the current best residual network on balanced and varied openings, then labelling those
   with Stockfish static `eval`; keep fresh positions disjoint from validation.
5. Screen the best width-64 and width-128 candidates in short SPRTs (2-3 s + 0.02 s) against
   `engine/nets/net-64-residual.bin`, then confirm the winner in a 10 s + 0.1 s gauntlet
   against Stockfish 19 at `UCI_Elo` 3000, 3100 and 3190. Watch nodes per second for the
   width-128 file before choosing it.
6. Check calibration by phase and material balance, not only global Brier loss, since the
   self-play corpus and Stockfish static evaluation can both be weak in tactical positions
   and extreme material imbalances. If needed, add a small blended result term or sample
   balanced positions more heavily in the full run.


## Result (17 December 2026)

Static Stockfish 19 evaluation labels were generated for the full 81.6M-position corpus and
used to train residual width 64, 128, 256 and 512 networks (`--target distill --lambda 0
--mode residual --alpha 1.0 --scale 400 --epochs 30`, cosine schedule, seed 1). Held-out
Stockfish-eval Brier loss fell from 0.007616 (hand) and 0.006535 (old `net-64-residual.bin`)
to 0.002772 (width 64), 0.002367 (width 128), 0.001975 (width 256) and 0.001641 (width 512).
In 2 s + 0.02 s SPRTs each wider net beat the previous width: width 128 vs 64 **+63.9 ± 18.8**
Elos, width 256 vs 128 **+46.2 ± 15.6**, width 512 vs 256 **+27.7 ± 12.2** (H1 accepted at
704, 832 and 1344 games). The width-512 net is `engine/nets/net-512-residual.bin`. On main
`2c38d48` with this net, the 900-game 10 s + 0.1 s Stockfish 19 gauntlet measured **3232 ± 18**
(54.3% against `UCI_Elo` 3190; `STRENGTH.md` has the table and faults). The older width-64
scale sweep (s500 vs s400 −38.6 ± 15.7; s320 vs s400 −8.4 ± 13.6 at cap) left scale 400
unchanged. Deeper depth-4 labels, pure or mixed, lost on both static and deep held-out
targets and were not promoted.
