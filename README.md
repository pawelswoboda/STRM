# STRM: a state-only, multi-timescale Tiny Recursive Model

Minimal code for the paper *Flat Recursive Reasoning: A Single-State Tiny Recursive Model with a Multi-Timescale
Readout*. It trains and evaluates **STRM**, the state-only model of the paper, and the **TRM** baseline
([Jolicoeur-Martineau, 2025](https://arxiv.org/abs/2510.04871)) on Sudoku-Extreme, Maze-Hard and PPBench, with
the paper's settings.

```
train.py                          both models, all three tasks: data loading, network, training, evaluation
train_stream.py                   segment-free STRM, all three tasks (not in the paper; see below)
train_stream_multi.py             segment-free STRM on N-Queens and Graph Coloring (several solutions per input)
dataset/build_sudoku_dataset.py   Sudoku-Extreme, 1k training puzzles x 1k augmentations
dataset/build_maze_aug_dataset.py Maze-Hard, 8 dihedral copies per training maze with recomputed labels
dataset/build_ppbench_dataset.py  PPBench, 6 puzzle types at 10x10, 10 augmentations per training puzzle
```

## The models

Both models use the same network, `net(h, u) = B2(B1(h + u))`, made of two post-norm blocks. Each block applies
token mixing and then a SwiGLU MLP. Token mixing is an MLP over the sequence for Sudoku and self-attention with RoPE
otherwise. The input `x` is the embedded puzzle with 16 register tokens. Training uses deep supervision for up to
16 segments with ACT halting, and the models are evaluated with an EMA of the weights after all 16 segments.

**TRM** keeps an answer state `z_H` and a latent state `z_L`:

```
per segment:  repeat H times:  repeat n times: z_L = net(z_L, z_H + x);  z_H = net(z_H, z_L)
              (only the last of the H cycles with gradient)          heads read z_H
```

**STRM** keeps a single state `s`, a bank of leaky integrators with one fixed rate per channel. The rates
`a_d` are log-spaced from 1 to `a_min`:

```
per segment:  repeat K times:  s = (1 - a^c) * s + a^c * net(rms_norm(s) + x)
              (only the last G calls with gradient)
              heads read only the slow channels of s (a_d <= R), rms-normalized among themselves
```

During training, each trajectory draws its own rate exponent `c ~ logU[1/J, J]` (rate jitter). At evaluation
`c = 1`. STRM has exactly the parameters of TRM, and the calls per segment and calls with gradient are matched:
`K = H (n + 1)` and `G = n + 1`.

## Setup

```bash
pip install -r requirements.txt     # PyTorch >= 2.5 with CUDA
python dataset/build_sudoku_dataset.py --output-dir data/sudoku-extreme-1k-aug-1000 --subsample-size 1000 --num-aug 1000
python dataset/build_maze_aug_dataset.py --output-dir data/maze-30x30-hard-1k-aug-8-relabeled
pip install git+https://github.com/approximatelabs/pencil-puzzle-bench   # only for building PPBench
python dataset/build_ppbench_dataset.py --output-dir data/ppbench-6type-10x10-aug-10
```

## Training

```bash
python train.py --task sudoku  --model strm --data-dir data/sudoku-extreme-1k-aug-1000 --seed 0
python train.py --task sudoku  --model trm  --data-dir data/sudoku-extreme-1k-aug-1000 --seed 0
python train.py --task maze    --model strm --data-dir data/maze-30x30-hard-1k-aug-8-relabeled --seed 0
python train.py --task maze    --model trm  --data-dir data/maze-30x30-hard-1k-aug-8-relabeled --seed 0
python train.py --task ppbench --model strm --data-dir data/ppbench-6type-10x10-aug-10 --seed 0
python train.py --task ppbench --model trm  --data-dir data/ppbench-6type-10x10-aug-10 --seed 0
```

Each command runs on one GPU; all runs in the paper used an RTX 5090 or RTX 4090. The presets in `train.py`
(`PRESETS`) hold the paper's settings. Any of them can be overridden from the command line, for example
`--lr 1e-4` or `--micro-batch-size 192`. The micro-batch size only changes memory use: gradients are
accumulated up to the global batch of 768.

Settings shared by all runs: hidden size 512, 2 blocks, 16 registers, AdamW (betas 0.9/0.95), weight decay on
matrices only, gradient clipping at 1.0, 2,000 warm-up steps, global batch 768, and EMA 0.999. The table lists
the settings that differ between runs. "Constant" means the learning rate stays flat after warm-up.

| task | model | recursion | lr (after warm-up) | weight decay | steps |
|---|---|---|---|---|---|
| Sudoku-Extreme | TRM | H 3, n 6 | 1e-4, cosine to 0 | 1.0 | 65,104 |
| Sudoku-Extreme | STRM | K 21, G 7, a_min 1/49, R 1/7, J 1.5 | 1.5e-4, cosine to 0.1x | 0.7 | 65,104 |
| Maze-Hard | TRM | H 3, n 4 | 1e-4, constant | 1.0 | 65,100 |
| Maze-Hard | STRM | K 15, G 5, a_min 1/13, R 1/sqrt(13), J 1.5 | 1.5e-4, constant | 0.7 | 65,100 |
| PPBench | TRM | H 3, n 4 | 1e-4, constant | 1.0 | 242,300 |
| PPBench | STRM | K 15, G 5, a_min 1/13, R 1/sqrt(13), J 1.5 | 1.5e-4, constant | 0.7 | 242,300 |

## Evaluation

Every `--eval-every` steps, the script evaluates the EMA weights and saves them to
`checkpoints/<task>_<model>_seed<seed>/step_<N>.pt`. It evaluates each split the data directory has, out of
`val`, `test` and `golden` (PPBench). For PPBench it also reports exact accuracy per puzzle type.

On Sudoku-Extreme the intermediate evaluations score only the first 10,000 puzzles of each split, and the final
one scores the whole test set (422,786 puzzles). To score a saved checkpoint on every split:

```bash
python train.py --task sudoku --model strm --data-dir data/sudoku-extreme-1k-aug-1000 --eval-only \
    --init-from checkpoints/sudoku_strm_seed0/step_65104.pt
```

## Pretrained checkpoints

`pretrained/` holds the EMA weights of two STRM runs on Sudoku-Extreme with the paper's settings (seeds 0 and 1).
For each run there is the final checkpoint and the best one, chosen by the intermediate evaluations on the first
10,368 test puzzles.

| file | seed | step | exact accuracy |
|---|---|---|---|
| `sudoku_strm_seed0_best.pt` | 0 | 39,060 | 91.3% |
| `sudoku_strm_seed0_final.pt` | 0 | 65,104 | 90.3% |
| `sudoku_strm_seed1_best.pt` | 1 | 52,080 | 93.0% (first 10,368 test puzzles) |
| `sudoku_strm_seed1_final.pt` | 1 | 65,104 | 92.1% |

Unless noted, the accuracy is on the whole test set (422,786 puzzles). To score a checkpoint:

```bash
python train.py --task sudoku --model strm --data-dir data/sudoku-extreme-1k-aug-1000 --eval-only \
    --init-from pretrained/sudoku_strm_seed1_final.pt
```

## Segment-free STRM (Sudoku-Extreme)

`train_stream.py` is a later variant of STRM that is not in the paper. It keeps the state, the rates and the
slow-channel readout, and drops segments, the halting head and rate jitter:

- **Noise.** Every call adds Gaussian noise (std 0.3) to what the network sees, in training and at inference:
  `s = (1 - a) * s + a * net(rms_norm(s) + noise + x)`.
- **Residual.** The change of a call is the RMS difference of `rms_norm(s)` after and before it. The residual
  is the mean change of the last 2 calls. A trajectory has converged when its residual is below a threshold.
- **Training.** Each puzzle runs 4 trajectories, which differ only by their noise. An optimizer micro-step
  advances them by a random number of calls without gradient (0 to 14) and then a random number with gradient
  (3 to 11), and detaches the state. The answer is decoded after every call with gradient; the call `j` calls
  before the last has weight `0.5^j`. Only the trajectory with the lowest answer loss gets the answer loss
  (winner-take-all). A convergence loss on the same trajectory trains the residual to be below 0.09 exactly
  when the decoded answer is right. A puzzle is replaced when one of its trajectories has converged, or after
  336 calls.
- **Inference.** The residual is checked after every call, and a puzzle stops at the first call at which it is
  below 0.07 (`--halt-delta`), or after 1,344 calls. With several trajectories per puzzle, the first one to
  converge gives the answer. No labels are used.

```bash
python train_stream.py --data-dir data/sudoku-extreme-1k-aug-1000 --seed 0
python train_stream.py --data-dir data/sudoku-extreme-1k-aug-1000 --eval-only \
    --init-from pretrained/sudoku_strm_stream_step10000.pt
```

Training takes 25,000 steps (about 11 hours on an RTX 5090, 27 GB with the default micro-batch of 96 puzzles).
Every 2,500 steps the script evaluates the EMA weights on the first 10,368 test puzzles, with 1 and with 4
trajectories per puzzle, and saves them. `--eval-examples 0` scores the whole test set.

`pretrained/sudoku_strm_stream_step10000.pt` holds the EMA weights of one run (seed 0) at step 10,000. On the
first 10,368 test puzzles it scores:

| trajectories per puzzle | exact accuracy | mean calls per trajectory |
|---|---|---|
| 1 | 99.29% | 83.2 |
| 4 | 99.82% | 36.6 |

The checkpoint was chosen by these intermediate evaluations, so the numbers are optimistic. Accuracy of this
run peaks between steps 10,000 and 15,000 and falls afterwards, so the last checkpoint is not the best one.

### PPBench (and Maze-Hard)

`--task ppbench` and `--task maze` switch to the attention network, the rates (down to 1/13) and the constant
learning rate of the paper's STRM runs on these tasks. The best PPBench run so far adds four changes, all set
on the command line:

- **Residual on the first register token** (`--conv-where register`). The residual is taken over the readout
  channels of register token 0 only, not over the whole state. After training, right answers settle at a
  residual near 0.001 and wrong ones near 0.01.
- **Separate thresholds.** The convergence loss puts its decision boundary at 0.010 (`--conv-delta`, with
  `--conv-kappa 0.002`); puzzles are replaced in training and stopped at inference at 0.003
  (`--replace-delta`, `--halt-delta`), inside the gap between right and wrong answers. A stop threshold close
  to `conv_delta` stops too early and costs more than 15 points.
- **Less noise** (`--noise 0.2`).
- **Exploration** (`--explore-prob 0.1`). With probability 0.1 a new puzzle is not replaced before a number of
  calls drawn uniformly from 1 to `max_calls`, so the model also trains on states long after convergence.

```bash
torchrun --nproc_per_node=2 train_stream.py --task ppbench --data-dir data/ppbench-6type-10x10-aug-10 --seed 0 \
    --conv-where register --conv-delta 0.010 --conv-kappa 0.002 --replace-delta 0.003 --halt-delta 0.003 \
    --noise 0.2 --explore-prob 0.1
```

With `torchrun --nproc_per_node=N` every process runs its share of the micro-steps on its own puzzles and the
gradients are summed, so the optimizer step is the same as on one GPU (`python train_stream.py ...` with the
same arguments). The run takes 150,000 steps: 31 hours on two RTX 5090 (22.5 GB each).

Exact accuracy of this run (one seed, EMA weights, 393 test and 61 golden puzzles):

| | 1 trajectory | 4 trajectories |
|---|---|---|
| test, final step | 85.5% | 90.8% |
| test, mean of the evaluations from step 60,000 on | 86.7% | 88.3% |
| golden, final step | 78.7% | 77.0% |

Inference takes about 145 calls per puzzle with 1 trajectory and 90 per trajectory with 4. For comparison, the
segmented STRM of the paper (`train.py`) reaches 84.7% on test at its final step in the same setup. The stop
threshold 0.003 was set from an earlier run and not tuned on this one. The same settings on Maze-Hard and
Sudoku-Extreme are untested.

## Segment-free STRM on N-Queens and Graph Coloring

`train_stream_multi.py` trains the segment-free STRM on puzzles whose inputs have several valid solutions:
N-Queens (8x8 and 10x10) and Graph Coloring (8 and 10 vertices), with the data, the split and the protocol of
GRAM ([Baek et al.](https://arxiv.org/abs/2605.19376)) and EBR ([Chen et al.](https://arxiv.org/abs/2611.08977)).
A model draws 20 samples per test input. It is scored by whether a sample is valid (N-Queens: accuracy; Graph
Coloring: the number of violated edges, summed over the test graphs) and by Cov@20, the share of an input's
solutions, at most 20, found among its 20 samples. This is not in the paper.

### The recipe

The rollout is the one of `train_stream.py`: the state with one rate per channel, noise on what the network
sees, the slow-channel readout, the residual and the stopping rule. Everything around a rollout is EBR's
multi-solution training, ported from its code one piece at a time. With the training of `train_stream.py`
instead (4 trajectories per input, the nearest valid solution as the target of the winner), the model reaches
EBR's accuracy on N-Queens but not its coverage, and it memorizes the training graphs on Graph Coloring (8
vertices, one seed: 14 violated edges and Cov@20 76 at best).

- **Rows.** A training example is a row, an (input, solution) pair, and the solution is the row's own label.
  Batches are built as by EBR's loader: the inputs are shuffled every epoch, and an input brings all its
  solutions, side by side.
- **Noisy solution start.** A new row starts from a random state in all channels, mixed with its own label at
  a strength `a ~ U[0, 1]`: `z' = (I - P) z + sqrt(1 - a^2) P z + a d(y)`, with `P` the projector on the row
  space of the output head and `d(y)` the direction that decodes to `y`. Inference starts from the random state.
- **Forward SXM.** Each row has 2 candidates per step: its state and the loser of its previous step. Both run
  the whole step without gradient, and the one whose last answer is nearest to the row's label wins. Only the
  winner's calls with gradient are recomputed and trained.
- **Reverse SXM.** At the last 3 calls with gradient, the target of a row is the nearest solution of its input
  that no other row of that input in the batch has taken (the rows take turns in the order of their smallest
  loss; all solutions are free again after 75% of them are taken). At the earlier calls the target is the row's
  own label.
- **Stay rule.** With probability 0.1 a converged row stays in the stream until it has run 2 to `stay_max`
  steps (TRM's halt exploration, which EBR keeps; `stay_max` is EBR's number of segments, 3 for N-Queens and 4
  for Graph Coloring).
- **2D rotary position encoding** over the board (`--rope 2d`): n x n for N-Queens, 1 x L for Graph Coloring.

What stays STRM's: the network (attention, 2 blocks, width 512; 6.8M parameters, EBR has 7.1M), the state
update and the readout, and the settings of the Sudoku run of `train_stream.py` (rates from 1 to 1/49, readout
from the channels with rate <= 1/7, noise 0.3, 0 to 14 calls without and 3 to 11 with gradient per step,
per-call loss weights `0.5^j`, convergence threshold 0.09, a row leaves below it or after 336 calls, AdamW
1.5e-4 with cosine decay to 0.1x, weight decay 0.7, EMA 0.999). There is no rate jitter. A sample stops at
inference when its residual is below 0.05 (`--halt-delta`), or after 1,344 calls.

The number of steps gives each run the training compute (FLOPs) of EBR's run on the same dataset:

| dataset | training inputs / rows | test inputs | steps (768 rows each) | EBR's steps | training compute |
|---|---|---|---|---|---|
| N-Queens 8x8 | 4,376 / 7,224 | 772 | 58,200 | 30,000 | 2.45 EFLOPs |
| N-Queens 10x10 | 36,907 / 108,234 | 6,513 | 94,300 | 45,000 | 5.82 EFLOPs |
| Graph Coloring, 8 vertices | 2,059 / 7,002 | 255 | 107,400 | 70,000 | 2.46 EFLOPs |
| Graph Coloring, 10 vertices | 1,542 / 13,465 | 192 | 124,700 | 70,000 | 3.98 EFLOPs |

### Setup and commands

The data builders and the scoring functions are EBR's own, read from a clone of its repository (tested at commit
`5036bda`). N-Queens is enumerated; Graph Coloring downloads GRAM's release from the Hugging Face Hub.

```bash
git clone https://github.com/wwillchen/ebr third_party/ebr
cd third_party/ebr
python -m dataset.build_nqueens_dataset --n 8 --output-dir ../../data/nqueens-8
python -m dataset.build_nqueens_dataset --n 10 --output-dir ../../data/nqueens-10
python -m dataset.build_graph_coloring_dataset --nodes 8 --output-dir ../../data/graph-coloring-8
python -m dataset.build_graph_coloring_dataset --nodes 10 --output-dir ../../data/graph-coloring-10
cd ../..

python train_stream_multi.py --data-dir data/nqueens-8 --seed 0
python train_stream_multi.py --data-dir data/nqueens-10 --seed 0
python train_stream_multi.py --data-dir data/graph-coloring-8 --seed 0
python train_stream_multi.py --data-dir data/graph-coloring-10 --seed 0
```

The defaults are the recipe. The name of the data directory selects the task, the number of steps and
`stay_max` (`RECIPES` in the script); every setting can be overridden on the command line. Each command runs
on one GPU. Every 2,000 steps the script evaluates the EMA weights on the test split under the protocol and
saves them to `checkpoints/<dataset>_strm_stream_seed<seed>/` (`step_<N>.pt`, `eval_step_<N>.json`).
Intermediate evaluations stop a sample after 336 calls, the last one after 1,344. `--resume` continues an
interrupted run from its saved state, with the result of an uninterrupted one. To score a checkpoint:

```bash
python train_stream_multi.py --data-dir data/nqueens-8 --eval-only \
    --init-from checkpoints/nqueens-8_strm_stream_seed0/step_58200.pt
```

A step trains 768 rows in one micro-step, which takes 18 to 66 GB of GPU memory (table below). A smaller
`--micro-batch-size` lowers the memory, but reverse SXM then assigns solutions among the rows of a micro-batch
only; that setting is untested.

### Results

All numbers are from final checkpoints (EMA weights), 20 samples per test input, and are means over two
training seeds and five evaluations each. "EBR, retrained" is EBR's code with its own recipes and protocol,
trained here with the same two seeds and evaluated the same way. EBR's published numbers are those of its
paper (three seeds).

N-Queens: accuracy (%) of the first sample (N = 1) and of one sample chosen out of 20 without labels (N = 20;
here the first one to converge), and Cov@20 (%).

| | 8x8, N = 1 | 8x8, N = 20 | 8x8, Cov@20 | 10x10, N = 1 | 10x10, N = 20 | 10x10, Cov@20 |
|---|---|---|---|---|---|---|
| EBR, published | 100 | 100 | 98.1 | 99.51 | 99.99 | 92.0 |
| EBR, retrained | 100.00 | 100.00 | 98.11 | 99.84 | 98.87 | 91.91 |
| segment-free STRM, this recipe | 99.97 | 99.97 | 98.06 | 99.97 | 99.99 | 89.39 |

Graph Coloring: violated edges summed over the test graphs (255 and 192 graphs) for N = 1 and N = 20, and
Cov@20 (%).

| | 8 vertices, N = 1 | 8, N = 20 | 8, Cov@20 | 10 vertices, N = 1 | 10, N = 20 | 10, Cov@20 |
|---|---|---|---|---|---|---|
| EBR, published | 0 | 0 | 89.0 | 0 | 0 | 85.3 |
| EBR, retrained | 0.8 | 0.2 | 89.31 | 0.6 | 1.3 | 84.64 |
| segment-free STRM, this recipe | 1.4 | 1.9 | 87.56 | 3.9 | 3.0 | 82.78 |

Per training seed (seed 0 / seed 1; five evaluations each), and the share of all samples that are valid answers
(one evaluation per seed, at the end of its training run):

| | N-Queens 8x8 | N-Queens 10x10 | Graph Coloring 8 | Graph Coloring 10 |
|---|---|---|---|---|
| Cov@20, EBR retrained | 98.15 / 98.08 | 92.04 / 91.79 | 89.38 / 89.23 | 84.86 / 84.41 |
| Cov@20, this recipe | 97.98 / 98.13 | 89.95 / 88.83 | 88.46 / 86.65 | 82.97 / 82.60 |
| standard deviation of Cov@20 over the evaluations of one checkpoint, EBR / this recipe | 0.31 / 0.44 | 0.18 / 0.23 | 0.51 / 0.70 | 0.60 / 0.86 |
| valid samples (%), mean of the seeds, EBR retrained / this recipe | 100.00 / 99.97 | 99.84 / 99.98 | 99.84 / 99.31 | 99.48 / 97.98 |

Cost on one H100, EBR retrained / this recipe (mean of the two seeds):

| | N-Queens 8x8 | N-Queens 10x10 | Graph Coloring 8 | Graph Coloring 10 |
|---|---|---|---|---|
| training time (hours) | 4.6 / 4.1 | 10.2 / 9.6 | 5.7 / 4.9 | 8.8 / 8.5 |
| peak GPU memory in training (GB) | 49 / 45 | 79 / 66 | 22 / 18 | 35 / 25 |
| inference, GFLOPs per sample | 103.2 / 14.5 | 191.1 / 43.4 | 47.7 / 12.8 | 103.8 / 21.8 |
| inference, ms per sample (batches of 1,024) | 0.65 / 0.19 | 1.18 / 0.56 | 0.32 / 0.18 | 0.67 / 0.29 |
| network calls per sample, this recipe | 13.0 | 26.5 | 21.1 | 25.7 |

![Valid samples and Cov@20 over the training compute](figures/nqueens_coloring_convergence.png)

Share of valid samples (top) and Cov@20 (bottom) on the test split over the training compute; mean of the two
seeds, the range between them shaded.

What the numbers say:

- **Accuracy is on par.** On N-Queens the first sample is right as often as EBR's (99.97% against 100.00% and
  99.84%). On Graph Coloring the recipe leaves a few more violated edges (1.4 and 3.9 against 0.8 and 0.6), and
  2.0% of its samples on 10 vertices are not valid colorings (EBR: 0.5%).
- **Coverage is equal on N-Queens 8x8 and 1.8 to 2.5 points lower on the other three datasets.** At half of the
  training compute the two methods are within 0.8 points; in the second half EBR gains 1.2 to 2.0 points and
  the recipe does not.
- **Inference is cheaper.** A sample costs 14 to 27% of EBR's FLOPs and 30 to 56% of its time, and every
  sample stops by the residual rule. Training takes 3 to 14% less time at equal compute.

Two parts of the recipe were ablated on Graph Coloring with 8 vertices (one seed, one evaluation; violated
edges for N = 1 / N = 20, Cov@20): the recipe 0 / 0, 89.1; without the stay rule (`--stay-prob 0`) 1 / 0, 88.9,
and many samples then never settle below a stricter stopping threshold; with rate jitter (`--rate-jitter 1.5`)
0 / 2, 87.0.

The share of valid samples is furthest from EBR's on Graph Coloring with 10 vertices. The variants below were
tried there on top of the recipe (final checkpoints, range of two evaluations; one seed unless two are given).
None gave a gain that held; two runs of one setting differ by 0.7 to 0.8 points:

| variant | valid samples on the test graphs (%) |
|---|---|
| the recipe, seed 0 / seed 1 | 98.2 to 98.5 / 99.0 to 99.2 |
| 7 calls with gradient per step (`--grad-min 7 --grad-max 7`), seed 0 / seed 1 | 99.3 to 99.5 / 98.6 to 98.7 |
| reverse SXM at all calls with gradient (`--sxm-late-calls 11`), seed 0 / seed 1 | 98.5 to 98.7 / 97.1 to 97.5 |
| any valid coloring counts as right in the convergence loss, seed 0 / seed 1 | 97.7 to 98.0 / 97.6 to 97.8 |
| Muon on the block matrices with EBR's optimizer settings, seed 0 / seed 1 | 98.3 to 98.5 / 98.2 to 98.4 |
| Muon on the block matrices, our learning rate, schedule and weight decay | 98.8 to 99.0 |
| EBR's numbers of calls per step | 98.5 |
| convergence loss at the last call with gradient only | 97.7 |
| 4 attention heads with a learned temperature each | 98.9 |
| the PPBench options above (register residual, its thresholds, exploration, noise 0.2) | 99.1 to 99.2, but no sample stops by the rule, and Cov@20 falls to 79 |
| readout from a quarter / three quarters of the channels | 95.0 to 95.3 / 98.9 to 99.0 |
| weight decay 0.1 (EBR's) / 1.0 / 1.5 / 2.0 | 78.3 / 98.7 to 98.8 / 98.6 to 98.9 / 96.0 to 96.2 |

With weight decay 0.1 the model memorizes the training graphs (99.9% valid samples on them). The code of the
variants that need more than a flag was removed from this script.

## Credits

- The network, the deep-supervision and ACT training, and `dataset/build_sudoku_dataset.py` and
  `dataset/common.py` follow the TRM code
  ([SamsungSAILMontreal/TinyRecursiveModels](https://github.com/SamsungSAILMontreal/TinyRecursiveModels), MIT).
- Torben Glass wrote the relabeled Maze-Hard data, the PPBench pipeline and its training recipe
  (`dataset/build_maze_aug_dataset.py`, `dataset/build_ppbench_dataset.py`).
- N-Queens and Graph Coloring: the multi-solution training in `train_stream_multi.py` (rows, noisy solution
  start, forward and reverse SXM, 2D rotary encoding) is ported from EBR
  ([wwillchen/ebr](https://github.com/wwillchen/ebr), MIT), whose data builders and scoring functions are used
  unchanged. The data and the split are GRAM's.
- PPBench: [approximatelabs/pencil-puzzle-bench](https://github.com/approximatelabs/pencil-puzzle-bench).
  Sudoku-Extreme and Maze-Hard: [sapientinc](https://huggingface.co/sapientinc).

## License

MIT
