#!/usr/bin/env python3
"""Segment-free STRM on inputs with several valid solutions (N-Queens, Graph Coloring) -- on top of train_stream.py.

The benchmarks and the protocol are those of GRAM ("Generative Recursive Reasoning", arXiv 2605.19376) and EBR
("Energy-Based Reasoners", arXiv 2611.08977): an input has several valid solutions, and a model is scored by
whether its samples are valid and by how many distinct solutions 20 samples find (Cov@20).

The rollout is that of train_stream.py (StreamSTRM): the state with one rate per channel, the noise on what the
network sees, the slow-channel readout, the residual, the numbers of calls of a step, the per-call loss weights
and the stopping rule at inference. Everything around a rollout is EBR's multi-solution training, ported from
its repository (dataset/puzzle_dataset.py, pretrain.py, models/energy.py, models/sxm.py):

  * Data. A puzzle is an input, and its rows puzzle_indices[p]:puzzle_indices[p + 1] are all its valid solutions.
    A slot of the training stream is a row: an (input, solution) pair, the solution being the row's own label.
  * Batches (RowBatches = EBR's loader). Every epoch shuffles the inputs; an input brings all its solution rows,
    in random order, side by side. Every optimizer step draws a new batch of global_batch_size rows; position i
    takes its new row only if the row there has left the stream, the rest of the batch is discarded.
  * Solution set. A row is graded against the solutions that came in with it: all solutions of its input, or
    only its own label if its input was the last one of the incoming batch (the one that may be cut to fit).
  * Noisy solution start. A new row starts from its own random draw in all channels, mixed with its label at a
    strength a ~ U[0, 1] by EBR's formula (MultiSolutionSTRM.noisy_solution_start). Evaluation starts from the
    random draw.
  * Forward SXM. Every row has `candidates` (2) candidates per step. Candidate 0 continues the row's state, the
    others continue the losers of the row's previous step (for a new row: their own random draw, mixed with the
    same label at the same strength). All are advanced through the whole step without gradient, with noise drawn
    in advance; the candidate whose last answer has the lowest loss against the row's own label wins. The
    winner's calls with gradient are then recomputed, from its state after the calls without gradient and with
    its own noise; its end is the row's next state, the losers' ends are the next challengers.
  * Reverse SXM. At the last sxm_late_calls (3) calls with gradient, the target of a row is the nearest solution
    of its set that no other row of the same input has taken: the rows of an input take turns in the order of
    their smallest loss, and all solutions are free again after ceil(sxm_refill (0.75) x solutions) turns. At
    the earlier calls with gradient the target is the row's own label. Every row is graded; the convergence loss
    counts an answer as right if it equals the target of that call.
  * Stay rule (TRM's halt exploration, which EBR keeps). With probability stay_prob (0.1), drawn anew at every
    step, a row whose residual is below the threshold leaves only once it has run U{2 .. stay_max} steps.
  * Position encoding (--rope 2d). EBR's rotary encoding over a board: half of the rotated channel pairs of every
    head turn with the row of a cell, the other half with its column. The board is n x n for N-Queens and
    1 x L for Graph Coloring; the register tokens sit in a row of their own above it. The tables are saved with
    the weights.

Not taken from EBR, because they are the model's own: the network and its size, how many calls a step has, when
a row leaves (residual below conv_delta, or max_calls), the loss weights, the optimizer (AdamW with a cosine
schedule) and the update itself.

Evaluation as in GRAM / EBR: eval_samples (20) independent samples per unique test input, each from its own
random start and run until its residual is below halt_delta (or eval_max_calls), scored against the rules of the
puzzle with EBR's own scoring functions, which are read from its repository (--ebr-dir). N = 1 is the first
sample; N = 20 is one sample chosen without labels (the first to converge; the majority vote is reported next to
it); Cov@20 is the share of an input's solutions (at most 20) found among its 20 samples.

The defaults are the recipe; RECIPES holds the number of steps per dataset.

Usage:
    python train_stream_multi.py --data-dir data/nqueens-8 --seed 0
    python train_stream_multi.py --data-dir data/graph-coloring-10 --seed 0
    python train_stream_multi.py --data-dir data/nqueens-8 --eval-only \
        --init-from checkpoints/nqueens-8_strm_stream_seed0/step_58200.pt
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import math
import os
import time
from dataclasses import dataclass, fields
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import train_stream as ts
from train import EMA, lr_at, rms_norm, trunc_normal_init_


@dataclass
class Config(ts.Config):
    task: str = "nqueens"          # nqueens | coloring: how answers are scored, and the board of the position encoding
    data_dir: str = "data/nqueens-8"
    mixer: str = "attn"
    halt_delta: float = 0.05
    micro_batch_size: int = 768    # rows per micro-step; the default is one micro-step per optimizer step
    eval_every: int = 2000

    # Training rows (see the module docstring)
    candidates: int = 2            # forward SXM: candidates per row and step (1 = none)
    noisy_start: bool = True       # a new row starts from the noisy version of its own solution (off: the random draw)
    sxm_late_calls: int = 3        # reverse SXM: the last calls with gradient that are graded against the assigned solution
    sxm_refill: float = 0.75       # ... and the share of an input's solutions after which all become free again
    stay_prob: float = 0.1         # with this probability a row must have run U{2 .. stay_max} steps before it leaves
    stay_max: int = 4              # (stay_prob 0 = off)
    rope: str = "2d"               # position encoding of the attention: 2d (row / column, as EBR) | 1d (as train.py)

    # Evaluation / run
    eval_samples: int = 20         # samples per unique input
    eval_rows: int = 16384         # samples per evaluation batch
    test_evals: str = "all"        # the test split is evaluated at: all evaluations | final (the last one) | none
    monitor_max_calls: int = 336   # call limit of a sample at intermediate evaluations (= max_calls of training);
                                   # the last evaluation and --eval-only use eval_max_calls
    save_samples: bool = False     # with --eval-only: also write samples_test.npz (answers, calls, residual, converged)
    ebr_dir: str = "third_party/ebr"  # clone of github.com/wwillchen/ebr: its scoring functions are used
    resume: bool = False           # continue from <checkpoint_dir>/resume_state.pt if it exists, and keep it up to date
    save_every_min: float = 30.0   # with --resume: also save the state this often (always at evaluations)
    stop_at: float = 0.0           # with --resume: unix time after which the state is saved and the run exits
    device: str = "cuda"


# Fields of train_stream.Config that have no meaning here (a row has candidates, not trajectories; the evaluation
# is the one of this file).
UNUSED = ("trajectories", "wta_eps", "eval_examples", "eval_batch_size", "eval_trajectories")

# Per dataset (the name of the data directory): the steps that equal EBR's training compute on it, and EBR's
# number of segments as the limit of the stay rule.
RECIPES = {
    "nqueens-8": dict(task="nqueens", steps=58200, stay_max=3),
    "nqueens-10": dict(task="nqueens", steps=94300, stay_max=3),
    "graph-coloring-8": dict(task="coloring", steps=107400, stay_max=4),
    "graph-coloring-10": dict(task="coloring", steps=124700, stay_max=4),
}


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        if f.name in ("vocab_size", "seq_len") + UNUSED:
            continue
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            p.add_argument(flag, dest=f.name, default=None, action=argparse.BooleanOptionalAction)
        else:
            p.add_argument(flag, dest=f.name, type=type(f.default), default=None)
    args = {k: v for k, v in vars(p.parse_args()).items() if v is not None}
    name = os.path.basename(os.path.normpath(args.get("data_dir", Config.data_dir)))
    cfg = Config(**{**RECIPES.get(name, {}), **args})
    cfg.checkpoint_dir = cfg.checkpoint_dir or f"checkpoints/{name}_strm_stream_seed{cfg.seed}"
    assert cfg.task in ("nqueens", "coloring") and cfg.test_evals in ("all", "final", "none")
    assert cfg.global_batch_size % cfg.micro_batch_size == 0 and cfg.candidates >= 1
    assert cfg.skip_max >= 0 and 1 <= cfg.conv_calls <= cfg.grad_min <= cfg.grad_max
    assert 0 < cfg.rate_min <= cfg.readout_max_rate <= 1.0 and cfg.eval_max_calls >= cfg.conv_calls
    assert cfg.rope in ("1d", "2d") and (cfg.rope == "1d" or cfg.mixer == "attn"), "--rope 2d belongs to --mixer attn"
    assert cfg.rate_jitter >= 1.0 and 0 <= cfg.stay_prob < 1 and (cfg.stay_prob == 0 or cfg.stay_max >= 2)
    assert cfg.sxm_late_calls >= 1 and 0 < cfg.sxm_refill <= 1
    assert cfg.conv_where in ("full", "readout", "register") and 0.0 <= cfg.explore_prob <= 1.0 and cfg.replace_delta >= 0
    return cfg


# ---------------------------------------------------------------------------------------
# Data: inputs with all their solutions
# ---------------------------------------------------------------------------------------
class Split:
    """A split on disk: the unique inputs [P, L], their solutions [P, S, L] (padded with 0 rows) and their number."""

    def __init__(self, data_dir: str, split: str):
        d = os.path.join(data_dir, split)
        rows_in, rows_out = np.load(os.path.join(d, "all__inputs.npy")), np.load(os.path.join(d, "all__labels.npy"))
        pi = np.load(os.path.join(d, "all__puzzle_indices.npy")).astype(np.int64)
        self.counts = np.diff(pi)
        assert pi[0] == 0 and pi[-1] == len(rows_in) and (self.counts > 0).all()
        assert (rows_in == np.repeat(rows_in[pi[:-1]], self.counts, axis=0)).all(), "the rows of a puzzle share one input"
        self.inputs = np.ascontiguousarray(rows_in[pi[:-1]]).astype(np.int32)
        P, S, L = len(self.counts), int(self.counts.max()), rows_in.shape[1]
        self.solutions = np.zeros((P, S, L), dtype=np.int8)
        slot = np.arange(len(rows_in)) - np.repeat(pi[:-1], self.counts)
        self.solutions[np.repeat(np.arange(P), self.counts), slot] = rows_out
        self.num_inputs = P


class RowBatches:
    """EBR's training batches (dataset/puzzle_dataset.py: _sample_batch, _iter_train) of (input, solution) rows.
    Every epoch shuffles the inputs; the next inputs are added with all their solutions, in random order, until
    `batch_size` rows are there (the last input is cut to fit); an epoch's last, partial batch is dropped. A pass
    is `epochs_per_iter` epochs, pass i draws from Philox(seed + i). The same calls on the same generator as
    EBR's, so the batches are EBR's for the same seed. next() -> (input id, solution index), each [batch_size].
    state() / load_state() give and restore its position (--resume)."""

    def __init__(self, counts: np.ndarray, batch_size: int, seed: int, epochs_per_iter: int = 500):
        self.counts, self.batch_size, self.seed, self.epochs_per_iter = np.asarray(counts, dtype=np.int64), batch_size, seed, epochs_per_iter
        assert int(self.counts.sum()) >= batch_size, "the batch is larger than one epoch"
        self.iters, self.rng, self.epoch, self.start = 0, None, 0, 0
        self.order = np.empty(0, dtype=np.int64)

    def __next__(self):
        while True:
            if self.rng is None:                                              # a new pass
                self.iters += 1
                self.rng = np.random.Generator(np.random.Philox(seed=self.seed + self.iters))
                self.epoch, self.start, self.order = 0, 0, np.empty(0, dtype=np.int64)
            if self.start >= self.order.size:
                if self.epoch >= self.epochs_per_iter:
                    self.rng = None
                    continue
                self.order, self.start = self.rng.permutation(self.counts.size), 0   # a new epoch: reshuffle the inputs
                self.epoch += 1
            pid, sol, size = [], [], 0
            while self.start < self.order.size and size < self.batch_size:
                group = int(self.order[self.start])
                puzzle = int(self.rng.integers(group, group + 1))             # EBR draws one puzzle of the group; a group is one input here
                self.start += 1
                take = min(int(self.counts[puzzle]), self.batch_size - size)
                sol.append(self.rng.choice(int(self.counts[puzzle]), take, replace=False))
                pid.append(np.full(take, puzzle, dtype=np.int64))
                size += take
            if size < self.batch_size:                                        # the epoch's last, partial batch
                self.start = self.order.size
                continue
            return np.concatenate(pid), np.concatenate(sol).astype(np.int64)

    def state(self):
        return {"iters": self.iters, "rng": None if self.rng is None else self.rng.bit_generator.state, "epoch": self.epoch,
                "start": self.start, "order": self.order.copy()}

    def load_state(self, state):
        self.iters, self.epoch, self.start, self.order = state["iters"], state["epoch"], state["start"], state["order"]
        self.rng = None
        if state["rng"] is not None:
            self.rng = np.random.Generator(np.random.Philox())
            self.rng.bit_generator.state = state["rng"]


# ---------------------------------------------------------------------------------------
# Model: the rollout of StreamSTRM inside EBR's training step
# ---------------------------------------------------------------------------------------
def stablemax_logprobs(logits):
    """log of the stable-max probabilities (as train.stablemax_cross_entropy), float64."""
    x = logits.double()
    s = torch.where(x < 0, 1 / (1 - x + 1e-30), x + 1)
    return torch.log(s / s.sum(-1, keepdim=True))


def board_rope_tables(cfg: Config):
    """cos / sin tables [seq_total, head_dim] of EBR's row / column rotary encoding (models/layers.py,
    RotaryEmbedding2D), in the form train.Attention applies them (pair j of a head = channels j and
    j + head_dim / 2): the first half of the pairs turns with the row, the second half with the column, both with
    the frequencies theta^(-2 i / (head_dim / 2)). Board: n x n (N-Queens) or 1 x seq_len (Graph Coloring); the
    register tokens are row -1, columns 0, 1, ..."""
    dim = cfg.hidden_size // cfg.num_heads
    assert dim % 4 == 0, "--rope 2d needs a head width divisible by 4"
    half = dim // 2
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, half, 2, dtype=torch.float32) / half))   # [dim / 4]
    if cfg.task == "nqueens":
        n = round(cfg.seq_len ** 0.5)
        assert n * n == cfg.seq_len
        cells = torch.arange(cfg.seq_len)
        row, col = cells // n, cells % n
    else:
        row, col = torch.zeros(cfg.seq_len, dtype=torch.long), torch.arange(cfg.seq_len)
    reg = torch.arange(cfg.puzzle_emb_len)
    row = torch.cat((torch.full_like(reg, -1), row)).float()
    col = torch.cat((reg, col)).float()
    angle = torch.cat((torch.outer(row, inv_freq), torch.outer(col, inv_freq)), -1)                # [seq_total, dim / 2]
    return torch.cat((angle, angle), -1).cos(), torch.cat((angle, angle), -1).sin()


class MultiSolutionSTRM(ts.StreamSTRM):
    def __init__(self, cfg: Config):
        super().__init__(cfg)
        if cfg.rope == "2d":   # part of the saved weights: a checkpoint does not load without the option
            cos, sin = board_rope_tables(cfg)
            self.net.cos = nn.Buffer(cos.to(self.net.cos.device), persistent=True)
            self.net.sin = nn.Buffer(sin.to(self.net.sin.device), persistent=True)

    def set_solutions(self, inputs: torch.Tensor, solutions: torch.Tensor, counts: torch.Tensor):
        """The training table: inputs [P, L] (int32), solutions [P, S, L] (int8, label 0 = not scored) and the number
        of solutions [P]. A batch names its rows by (row of this table, solution index)."""
        self.table = dict(inputs=inputs, solutions=solutions, counts=counts)

    def start_state(self, rows: int, device) -> torch.Tensor:
        """The random start of a row or a sample [rows, seq_total, D]: its own draw in all channels (EBR's random
        start state; s_init is not used)."""
        return trunc_normal_init_(torch.empty(rows, self.cfg.seq_total, self.cfg.hidden_size, device=device))

    def noisy_solution_start(self, labels: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """EBR's noisy solution initialization (models/energy.py) for the state of STRM. labels [R, L] (0: not
        scored), strength a [R] -> start states [R, seq_total, D]: a random draw z in all channels, on the scored
        cells moved towards a state that decodes to the label,
            z' = (I - P) z + sqrt(1 - a^2) P z + a d(y),
        with P the projector on the row space of the head (it reads the readout channels only) and d(y) the
        direction of its pseudo-inverse for the token y, at the length of P z of a random draw. a = 0 is the random
        draw; at a = 1 the part of the state that the head reads is d(y)."""
        cfg = self.cfg
        z = self.start_state(labels.shape[0], labels.device)
        w = self.lm_head.weight.detach().float() * self.readout_mask                         # [V, D]: what the head reads
        pinv = torch.linalg.pinv(w)                                                          # [D, V]
        project = pinv @ w                                                                   # [D, D], symmetric
        rank = float(torch.linalg.matrix_rank(w))
        directions = pinv.T / pinv.T.norm(dim=-1, keepdim=True).clamp_min(1e-12) * math.sqrt(rank)
        cells = z[:, cfg.puzzle_emb_len:]
        a = a.float().view(-1, 1, 1) * (labels != 0)[..., None]
        along = cells @ project
        z[:, cfg.puzzle_emb_len:] = cells - along + torch.sqrt(1 - a.square()) * along + a * directions[labels.long()]
        return z

    def change(self, normed, before):
        """The change of a call [R], as in StreamSTRM.calls: RMS of the difference of rms_norm(s) after and before
        it, over the part of the state named by --conv-where."""
        d = normed - before
        if self.cfg.conv_where == "register":   # the first register token
            d = d[:, :1]
        if self.cfg.conv_where != "full":       # readout channels only (mean over those)
            d = d * self.readout_mask * (self.readout_mask.numel() / self.readout_mask.sum()).sqrt()
        return (d.square().mean(dim=(-1, -2)) + 1e-12).sqrt()

    def calls_rows(self, s, x, noise, rate, decode=False):
        """StreamSTRM.calls with the noise of every call given (std included; one tensor per call) and a rate per
        row (rate [R, 1, D] or [1, 1, D]). decode: True (logits after every call) | "last" | False."""
        changes, logits = [], []
        normed = rms_norm(s, self.cfg.rms_norm_eps)
        for i, eps in enumerate(noise):
            s = (1 - rate) * s + rate * self.net((normed.to(torch.bfloat16) + eps) + x).float()
            before, normed = normed, rms_norm(s, self.cfg.rms_norm_eps)
            changes.append(self.change(normed, before))
            if decode is True or (decode == "last" and i == len(noise) - 1):
                logits.append(self.decode(s))
        return s, changes, logits

    @staticmethod
    def solution_nll(logits: torch.Tensor, sols: torch.Tensor) -> torch.Tensor:
        """logits [R, L, V], solutions [R, S, L] (0: not scored) -> the mean cell loss of every solution [R, S]
        (float64; EBR's _solution_ce)."""
        nll = -stablemax_logprobs(logits).gather(2, sols.transpose(1, 2)).transpose(1, 2)    # [R, S, L]
        scored = sols != 0
        return (nll * scored).sum(-1) / scored.sum(-1).clamp_min(1)

    def assign_rows(self, cost: torch.Tensor, pid: torch.Tensor, nsol: torch.Tensor) -> torch.Tensor:
        """EBR's _assign_without_reuse (models/sxm.py) for rows that each have at least two solutions: cost [n, S]
        (inf: not a solution), the input of every row [n] and its number of solutions [n] -> the solution every row
        is graded against [n]. The rows of one input take turns in the order of their smallest cost (ties: row
        order); each takes its lowest-cost solution that is still free, or its nearest one if none is; once
        ceil(sxm_refill x solutions) rows of the input have taken one, all its solutions are free again."""
        n, S = cost.shape
        dev = cost.device
        uniq, inv = torch.unique(pid, return_inverse=True)
        U = uniq.numel()
        distinct = torch.zeros(U, dtype=torch.long, device=dev).scatter_(0, inv, nsol.long())
        refill_after = torch.ceil(distinct.double() * self.cfg.sxm_refill).long().clamp_min(1)
        order = torch.argsort(cost.min(-1).values, stable=True)
        order = order[torch.argsort(inv[order], stable=True)]
        rows_per_input = torch.bincount(inv, minlength=U)
        first = torch.cumsum(rows_per_input, 0) - rows_per_input              # where every input starts in `order`
        turn = torch.empty_like(inv)
        turn[order] = torch.arange(n, device=dev) - first[inv[order]]
        nearest = cost.argmin(-1)
        slot, filled = nearest.clone(), torch.isfinite(cost)
        taken = torch.zeros(U, S, dtype=torch.bool, device=dev)
        since = torch.zeros(U, dtype=torch.long, device=dev)
        for t in range(int(rows_per_input.max())):
            playing = turn == t
            free = filled & ~taken[inv]
            pick = torch.where(free, cost, torch.inf).argmin(-1)
            pick = torch.where(free.any(-1), pick, nearest)
            slot = torch.where(playing, pick, slot)
            taken[inv[playing], pick[playing]] = True
            since += torch.bincount(inv[playing], minlength=U)
            refill = since >= refill_after
            taken &= ~refill[:, None]
            since[refill] = 0
        return slot

    def row_targets(self, nll, real, has_set, own, pid, nsol) -> torch.Tensor:
        """EBR's reverse_sxm_targets: nll [B, S], real [B, S] -> the solution every row is graded against [B]. A
        row without a set keeps its own label, a row with one solution is graded against it, the rows with
        several go through assign_rows."""
        cost = nll.masked_fill(~real, float("inf"))
        slot = torch.where(has_set, cost.argmin(-1), own)
        several = has_set & (nsol >= 2)
        if bool(several.any()):
            slot[several] = self.assign_rows(cost[several], pid[several], nsol[several])
        return slot

    def initial_carry(self, batch):
        B, C, dev = batch["pid"].shape[0], self.cfg.candidates, batch["pid"].device
        shape = (B, self.cfg.seq_total, self.cfg.hidden_size)
        return dict(s=torch.empty(shape, device=dev), chal=torch.empty((C - 1,) + shape, device=dev),   # the row's state, its benched losers
                    calls=torch.zeros(B, dtype=torch.int32, device=dev), steps=torch.zeros(B, dtype=torch.int32, device=dev),
                    halted=torch.ones(B, dtype=torch.bool, device=dev),      # every position takes a row first
                    pid=torch.zeros(B, dtype=torch.int64, device=dev), sol=torch.zeros(B, dtype=torch.int64, device=dev),
                    has_set=torch.zeros(B, dtype=torch.bool, device=dev),
                    c=torch.ones(B, device=dev),                             # rate exponent of the row (--rate-jitter)
                    min_calls=torch.zeros(B, dtype=torch.int32, device=dev))   # --explore-prob: no leaving before

    def forward(self, carry, batch):
        """One training micro-step on B rows (see the module docstring). batch: the incoming rows pid, sol [B] and
        `last`, the input of the last row of the whole incoming batch."""
        cfg, C = self.cfg, self.cfg.candidates
        halted = carry["halted"]
        B, dev = halted.shape[0], halted.device
        idx = torch.arange(B, device=dev)
        pid = torch.where(halted, batch["pid"], carry["pid"])
        own = torch.where(halted, batch["sol"], carry["sol"])
        has_set = torch.where(halted, batch["pid"] != batch["last"], carry["has_set"])
        calls = torch.where(halted, 0, carry["calls"])
        steps = torch.where(halted, 0, carry["steps"])
        x = self.embed(self.table["inputs"][pid])
        nsol = self.table["counts"][pid]
        sols = self.table["solutions"][pid][:, :int(nsol.max())].long()       # [B, S, L]
        real = torch.arange(sols.shape[1], device=dev)[None] < nsol[:, None]  # [B, S]: a solution, not padding
        label = sols[idx, own]                                                # [B, L]: the row's own solution
        counts = (label != 0).sum(-1)
        with torch.no_grad():   # new rows: their own random draw per candidate, mixed with the label at one strength per row
            a = torch.rand(B, device=dev) if cfg.noisy_start else torch.zeros(B, device=dev)
            new = halted.view(-1, 1, 1)
            s = torch.where(new, self.noisy_solution_start(label, a), carry["s"])
            chal = [torch.where(new, self.noisy_solution_start(label, a), carry["chal"][i]) for i in range(C - 1)]
            jitter = torch.exp((2 * torch.rand(B, device=dev) - 1) * math.log(cfg.rate_jitter)) if cfg.rate_jitter > 1 else torch.ones(B, device=dev)
            c = torch.where(halted, jitter, carry["c"])
        rate = self.rates.view(1, 1, -1) ** c.view(-1, 1, 1)

        n_free, n_grad = self.rng.randint(0, cfg.skip_max), self.rng.randint(cfg.grad_min, cfg.grad_max)
        shape = (cfg.seq_total, cfg.hidden_size)
        with torch.no_grad():   # forward SXM: every candidate through the whole step, without gradient, with noise drawn in advance
            noise = [cfg.noise * torch.randn((C * B,) + shape, device=dev, dtype=torch.bfloat16) for _ in range(n_free + n_grad)]
            cand, xc, rc = torch.cat([s] + chal, 0), x.repeat(C, 1, 1), rate.repeat(C, 1, 1)
            pre, pre_changes, _ = self.calls_rows(cand, xc, noise[:n_free], rc)
            if C > 1:
                ends, _, end_logits = self.calls_rows(pre, xc, noise[n_free:], rc, decode="last")
                own_nll = self.solution_nll(end_logits[0], label.repeat(C, 1)[:, None])[:, 0].view(C, B)   # against the row's own label
                winner = own_nll.argmin(0)                                                              # [B]
                is_winner = (torch.arange(C, device=dev)[:, None] == winner[None]).to(torch.int8)
                losers = torch.argsort(is_winner, dim=0, stable=True)[:C - 1]                           # [C - 1, B], in candidate order
                ends = ends.view(C, B, *shape)
                new_chal = torch.stack([ends[losers[i], idx] for i in range(C - 1)])
                del ends, end_logits
            else:
                winner, new_chal = torch.zeros(B, dtype=torch.long, device=dev), carry["chal"]
            pick = lambda t: t.view(C, B, *t.shape[1:])[winner, idx]  # noqa: E731
            start, own_noise = pick(pre), [pick(e) for e in noise[n_free:]]
            free_changes = [pick(ch) for ch in pre_changes]
            del noise, cand, pre
        # the winner's calls with gradient, recomputed from its state after the calls without and with its own noise
        s, changes, logits = self.calls_rows(start, x, own_noise, rate, decode=True)

        # targets: the row's own label; at the last sxm_late_calls calls the solution assigned without reuse (reverse SXM)
        answer, correct, slots = [], [], []
        for j, lg in enumerate(logits):
            nll = self.solution_nll(lg, sols)                                 # [B, S]
            with torch.no_grad():
                late = n_grad - 1 - j < cfg.sxm_late_calls
                slot = self.row_targets(nll.detach(), real, has_set, own, pid, nsol) if late else own
                target = sols[idx, slot]
                correct.append(((lg.argmax(-1) == target) | (target == 0)).all(-1))
                slots.append(slot)
            answer.append(nll.gather(1, slot[:, None]).squeeze(1))
        # Per call with gradient: the answer loss and (once conv_calls calls with gradient lie behind it) the
        # convergence loss, the call j calls before the last one with weight decay ** j. Every row is graded.
        lm_loss, conv_loss, conv_norm = 0.0, 0.0, 0.0
        for j in range(n_grad):
            weight = cfg.call_loss_decay ** (n_grad - 1 - j)
            lm_loss = lm_loss + weight * answer[j].sum()
            if j + 1 >= cfg.conv_calls:
                residual = torch.stack(changes[j + 1 - cfg.conv_calls:j + 1], 0).mean(0)
                bce = F.binary_cross_entropy_with_logits((cfg.conv_delta - residual) / cfg.conv_kappa,
                                                         correct[j].to(residual.dtype), reduction="none")
                conv_loss = conv_loss + weight * bce.sum()
                conv_norm += weight
        conv_loss = conv_loss / conv_norm
        loss = lm_loss + cfg.conv_weight * conv_loss

        with torch.no_grad():
            # the residual after every call of this step, on the winner: a row leaves once it was below the threshold
            all_changes = torch.stack(free_changes + [ch.detach() for ch in changes], 0)
            lowest = all_changes.unfold(0, cfg.conv_calls, 1).mean(-1).amin(0)
            calls, steps = calls + n_free + n_grad, steps + 1
            min_calls = carry["min_calls"]
            if cfg.explore_prob > 0:   # as train_stream.py: one draw per new row, kept while it stays
                draw = (torch.rand(B, device=dev) < cfg.explore_prob) * torch.randint(1, cfg.max_calls + 1, (B,), device=dev, dtype=torch.int32)
                min_calls = torch.where(halted, draw, min_calls)
            leave = ((lowest < (cfg.replace_delta or cfg.conv_delta)) & (calls >= min_calls)) | (calls >= cfg.max_calls)
            if cfg.stay_prob > 0:
                need = (torch.rand(B, device=dev) < cfg.stay_prob) * torch.randint(2, cfg.stay_max + 1, (B,), device=dev)
                leave = (leave & (steps >= need)) | (calls >= cfg.max_calls)
            # metrics of the rows that leave
            pred = logits[-1].argmax(-1)
            is_solution = ((pred[:, None] == sols) | (sols == 0)).all(-1) & real          # [B, S]
            target = sols[idx, slots[-1]]
            cells = ((pred == target) & (target != 0)).sum(-1)
            metrics = {"count": leave.sum(),
                       "accuracy": torch.where(leave, cells / counts.clamp_min(1), 0).sum(),
                       "exact_accuracy": (leave & correct[-1]).sum(),                     # equal to the target of the last call
                       "any_accuracy": (leave & is_solution.any(-1)).sum(),               # equal to a solution of the input
                       "own_accuracy": (leave & is_solution[idx, own]).sum(),             # equal to the row's own label
                       "conv_accuracy": (leave & ((residual < cfg.conv_delta) == correct[-1])).sum(),
                       "calls": torch.where(leave, calls, 0).sum(), "steps": torch.where(leave, steps, 0).sum(),
                       "moved": (leave & (slots[-1] != own)).sum(),                       # graded against another solution than its own
                       "first_wins": (leave & (winner == 0)).sum(),                       # candidate 0 won the last step
                       "lm_loss": lm_loss.detach(), "conv_loss": conv_loss.detach()}
        return dict(s=s.detach(), chal=new_chal, calls=calls, steps=steps, halted=leave, pid=pid, sol=own, has_set=has_set, c=c,
                    min_calls=min_calls), loss, metrics


# ---------------------------------------------------------------------------------------
# Evaluation: samples per unique input, scored by the rules of the puzzle with EBR's functions
# ---------------------------------------------------------------------------------------
EBR_FUNCTIONS = ("nqueens_solutions", "nqueens_valid", "score_nqueens", "coloring_adjacency", "canonical", "all_colorings",
                 "score_graph_coloring")


def ebr_scoring(ebr_dir: str) -> Dict[str, object]:
    """The scoring functions of EBR's evaluators/gram.py, executed from its repository (they need NumPy only)."""
    path = os.path.join(ebr_dir, "evaluators", "gram.py")
    assert os.path.exists(path), f"{path} not found: --ebr-dir must point to a clone of github.com/wwillchen/ebr"
    tree = ast.parse(open(path).read())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in EBR_FUNCTIONS)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "COV_CAP" for t in n.targets))]
    assert {n.name for n in keep if isinstance(n, ast.FunctionDef)} == set(EBR_FUNCTIONS), f"{path} has changed"
    scope: Dict[str, object] = {"np": np, "product": itertools.product}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), scope)
    return scope


@torch.inference_mode()
def sample_answers(model: MultiSolutionSTRM, inputs: torch.Tensor, cfg: Config, samples: int, chunk: int = 7, max_calls: int = 0):
    """`samples` independent samples per input, each from its own random start and run until its residual is below
    halt_delta (checked after every call, as in train_stream.evaluate) or max_calls (default: eval_max_calls).
    inputs [U, L] -> answers [samples, U, L] (int8), calls, residual, converged [samples, U]."""
    max_calls = max_calls or cfg.eval_max_calls
    compiled = model.net.__dict__.pop("forward", None)  # run the net eagerly here: the batch size changes
    U, L, dev = inputs.shape[0], inputs.shape[1], inputs.device
    total = samples * U
    answers = torch.zeros(total, L, dtype=torch.int8, device=dev)
    n_calls = torch.zeros(total, dtype=torch.int32, device=dev)
    last_residual = torch.zeros(total, dtype=torch.float32, device=dev)
    did_converge = torch.zeros(total, dtype=torch.bool, device=dev)
    for start in range(0, total, cfg.eval_rows):
        rows = torch.arange(start, min(start + cfg.eval_rows, total), device=dev)  # row r: sample r // U of input r % U
        x = model.embed(inputs[rows % U])
        s = model.start_state(len(rows), dev)
        recent: List[torch.Tensor] = []  # the changes of the last conv_calls calls
        call = 0
        while call < max_calls and len(rows):
            s, changes, logits = model.calls(s, x, min(chunk, max_calls - call), decode=True)
            done = torch.zeros(len(rows), dtype=torch.bool, device=dev)
            for change, call_logits in zip(changes, logits):
                call += 1
                recent = (recent + [change])[-cfg.conv_calls:]
                residual = torch.stack(recent, 0).mean(0)
                converged = (residual < cfg.halt_delta) & (call >= cfg.conv_calls)
                stop = (converged if call < max_calls else torch.ones_like(converged)) & ~done
                answers[rows[stop]] = call_logits.argmax(-1)[stop].to(torch.int8)
                n_calls[rows[stop]] = call
                last_residual[rows[stop]] = residual[stop].float()
                did_converge[rows[stop]] = converged[stop]
                done = done | stop
            keep = ~done
            s, x, rows = s[keep], x[keep], rows[keep]
            recent = [c[keep] for c in recent]
    if compiled is not None:
        model.net.forward = compiled
    shape = (samples, U)
    return (answers.view(*shape, L).cpu().numpy(), n_calls.view(shape).cpu().numpy(),
            last_residual.view(shape).cpu().numpy(), did_converge.view(shape).cpu().numpy())


def first_converged(calls: np.ndarray, residual: np.ndarray, converged: np.ndarray) -> np.ndarray:
    """Per input, the sample that inference with several trajectories returns: the first to converge (fewest calls;
    among equals the lowest residual), and the lowest residual if none converged. [samples, U] -> [U]."""
    key = np.where(converged, calls.astype(np.float64), np.inf) + 1e-3 * np.clip(residual, 0, 999)
    return np.where(converged.any(0), key.argmin(0), residual.argmin(0))


def majority(answers: np.ndarray) -> np.ndarray:
    """Per input, the first sample that carries the most frequent answer. [samples, U, L] -> [U]."""
    out = np.zeros(answers.shape[1], dtype=np.int64)
    for u in range(answers.shape[1]):
        seen: Dict[bytes, List[int]] = {}
        for i in range(answers.shape[0]):
            seen.setdefault(answers[i, u].tobytes(), [0, i])[0] += 1
        out[u] = max(seen.values(), key=lambda c: (c[0], -c[1]))[1]
    return out


def score(task: str, ebr: Dict[str, object], inputs: np.ndarray, answers: np.ndarray, calls: np.ndarray, residual: np.ndarray,
          converged: np.ndarray, rows_per_input: np.ndarray, nodes: int = 0) -> Dict[str, float]:
    """GRAM / EBR scores of the samples of a set of inputs. Both tasks: acc_n1 (the first sample is valid, %),
    acc_n20_first / acc_n20_vote (the sample chosen without labels is valid), cov20, valid_samples (% of all
    samples), oracle (% of inputs with a valid sample), calls. Graph Coloring also: conflicts (violated edges,
    summed over the test graphs) of the first sample and of the chosen one."""
    U = inputs.shape[0]
    pick = {"first": first_converged(calls, residual, converged), "vote": majority(answers)}
    selected = {k: answers[v, np.arange(U)][None] for k, v in pick.items()}
    out = {"inputs": float(U), "samples": float(answers.shape[0])}
    if task == "nqueens":
        full = ebr["score_nqueens"](inputs, answers, rows_per_input)
        out.update(acc_n1=100 * full["acc_n1"], cov20=100 * full["cov20"])
        for k, sel in selected.items():
            out[f"acc_n20_{k}"] = 100 * ebr["score_nqueens"](inputs, sel, rows_per_input)["acc_n1"]
        n = int(round(inputs.shape[1] ** 0.5))
        ok = np.array([[ebr["nqueens_valid"](a, n) and not ((inputs[u] == 2) & (a != 2)).any() for u, a in enumerate(row)] for row in answers])
        w = rows_per_input / rows_per_input.sum()
        out.update(valid_samples=100 * float(ok.mean(0) @ w), oracle=100 * float(ok.any(0) @ w))
        # EBR's function counts distinct valid answers by their bytes; a model that writes the padding token into an
        # empty cell then yields several "solutions" for one queen placement. Strict: distinct queen placements,
        # at most as many as the input has solutions (and at most 20).
        cap = np.minimum(rows_per_input, 20)
        found = sum(min(len({(a == 2).tobytes() for a, good in zip(answers[:, u], ok[:, u]) if good}), int(cap[u])) for u in range(U))
        out["cov20_strict"] = 100 * found / cap.sum()
    else:
        full = ebr["score_graph_coloring"](inputs, answers[:, :, :nodes], nodes)
        out.update(conflicts_n1=float(full["conflicts_n1"]), cov20=100 * full["cov20"])
        for k, sel in selected.items():
            out[f"conflicts_n20_{k}"] = float(ebr["score_graph_coloring"](inputs, sel[:, :, :nodes], nodes)["conflicts_n1"])
        # valid = a proper coloring in canonical color order (EBR's rule); per graph: its samples that are valid
        ok = np.zeros(answers.shape[:2], bool)
        found = total = 0
        for u in range(U):
            adj = ebr["coloring_adjacency"](inputs[u], nodes)
            sols = ebr["all_colorings"](adj)
            colors = [tuple(int(v) - 3 for v in answers[i, u, :nodes]) for i in range(answers.shape[0])]
            ok[:, u] = [c in sols for c in colors]
            found += len({c for c in colors if c in sols})
            total += len(sols)
        out.update(acc_n1=100 * float(ok[0].mean()), valid_samples=100 * float(ok.mean()), oracle=100 * float(ok.any(0).mean()),
                   cov20_uncapped=100 * found / total)   # all solutions in the denominator, also beyond 20
        for k, v in pick.items():
            out[f"acc_n20_{k}"] = 100 * float(ok[v, np.arange(U)].mean())
    out.update(calls=float(calls.mean()), calls_first=float(calls[pick["first"], np.arange(U)].mean()), converged=100 * float(converged.mean()))
    return out


# ---------------------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------------------
def main():
    return run(parse_args())


def run(cfg: Config):
    device = torch.device(cfg.device)
    cuda = device.type == "cuda"
    torch.manual_seed(cfg.seed)

    with open(os.path.join(cfg.data_dir, "train", "dataset.json")) as f:
        meta = json.load(f)
    cfg.vocab_size, cfg.seq_len = int(meta["vocab_size"]), int(meta["seq_len"])
    nodes = int(meta.get("nodes", 0))   # Graph Coloring: the first `nodes` positions are the vertices
    train, test = Split(cfg.data_dir, "train"), Split(cfg.data_dir, "test")
    ebr = ebr_scoring(cfg.ebr_dir)

    with torch.device(device):
        model = MultiSolutionSTRM(cfg)
    model.set_solutions(torch.from_numpy(train.inputs).to(device), torch.from_numpy(train.solutions).to(device),
                        torch.from_numpy(train.counts).to(device))
    if cfg.init_from:
        model.load_state_dict(torch.load(cfg.init_from, map_location=device))
    if cfg.compile:  # only the net: the number of calls changes from step to step
        model.net.forward = torch.compile(model.net.forward)
    print(f"[{cfg.task} / segment-free strm, several solutions] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params | "
          f"{train.num_inputs} training inputs with {int(train.counts.sum())} solutions (at most {train.solutions.shape[1]} per input), "
          f"{test.num_inputs} test inputs | {cfg}", flush=True)

    def run_eval(step, final):
        """The test split under the protocol; an intermediate evaluation limits a sample to monitor_max_calls calls."""
        results, limit = {}, cfg.eval_max_calls if final else min(cfg.monitor_max_calls, cfg.eval_max_calls)
        if not (cfg.test_evals == "none" or (cfg.test_evals == "final" and not final)):
            t = time.time()
            answers, calls, residual, converged = sample_answers(model, torch.from_numpy(test.inputs).to(device), cfg, cfg.eval_samples, max_calls=limit)
            m = score(cfg.task, ebr, test.inputs, answers, calls, residual, converged, test.counts, nodes)
            m.update(max_calls=float(limit), seconds=time.time() - t)
            if cfg.save_samples and cfg.eval_only:
                os.makedirs(cfg.checkpoint_dir, exist_ok=True)
                np.savez_compressed(os.path.join(cfg.checkpoint_dir, "samples_test.npz"), inputs=test.inputs, answers=answers, calls=calls,
                                    residual=residual, converged=converged, rows_per_input=test.counts)
            results["test"] = m
            print(f"[eval test @ step {step} | {cfg.eval_samples} samples, at most {limit} calls] " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        with open(os.path.join(cfg.checkpoint_dir, f"eval_step_{step}.json"), "w") as f:
            json.dump(results, f, indent=1)

    if cfg.eval_only:
        return run_eval(0, final=True)

    params = list(model.parameters())
    optimizer = torch.optim.AdamW([{"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg.weight_decay},
                                   {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
                                  lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    ema = EMA(model, cfg.ema_rate)
    accum = cfg.global_batch_size // cfg.micro_batch_size
    batches = RowBatches(train.counts, cfg.global_batch_size, cfg.seed)   # a batch is cut into the micro-batches by position
    carries = [None] * accum  # one persistent stream of rows per micro-batch slot
    running: Dict[str, torch.Tensor] = {}
    t0, eval_seconds = time.time(), 0.0

    # --resume: everything the next step depends on, so that a continued run equals an uninterrupted one
    state_path = os.path.join(cfg.checkpoint_dir, "resume_state.pt")
    run_keys = ("data_dir", "checkpoint_dir", "init_from", "eval_only", "log_every", "compile", "resume", "save_every_min",
                "stop_at", "ebr_dir", "eval_rows", "device", "test_evals", "save_samples")
    settings = {k: v for k, v in vars(cfg).items() if k not in run_keys}
    first_step, last_save = 1, time.time()

    def save_state(step):
        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        torch.save({"step": step, "settings": settings, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "ema": ema.shadow, "carries": carries, "batches": batches.state(), "running": running,
                    "calls_rng": model.rng.getstate(), "elapsed": time.time() - t0, "eval_seconds": eval_seconds,
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if cuda else None},
                   state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)

    if cfg.resume and os.path.exists(state_path):
        saved = torch.load(state_path, map_location=device, weights_only=False)   # our own file: it holds NumPy and Python state
        changed = {k: (saved["settings"].get(k), v) for k, v in settings.items() if saved["settings"].get(k) != v}
        assert not changed, f"{state_path} was written with other settings (saved, now): {changed}"
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        ema.shadow, carries, running = saved["ema"], saved["carries"], saved["running"]
        batches.load_state(saved["batches"])
        model.rng.setstate(saved["calls_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if cuda:
            torch.cuda.set_rng_state_all([r.cpu() for r in saved["cuda_rng"]])
        first_step, t0, eval_seconds = saved["step"] + 1, time.time() - saved["elapsed"], saved["eval_seconds"]
        print(f"[resume] continuing after step {saved['step']} from {state_path}", flush=True)

    for step in range(first_step, cfg.steps + 1):
        row_pid, row_sol = next(batches)
        for slot in range(accum):
            part = slice(slot * cfg.micro_batch_size, (slot + 1) * cfg.micro_batch_size)
            batch = {"pid": torch.from_numpy(row_pid[part]).to(device), "sol": torch.from_numpy(row_sol[part]).to(device),
                     "last": torch.tensor(int(row_pid[-1]), device=device)}
            carries[slot] = carries[slot] or model.initial_carry(batch)
            carries[slot], loss, metrics = model(carries[slot], batch)
            ((1 / cfg.global_batch_size) * loss).backward()
            for k, v in metrics.items():
                running[k] = running.get(k, 0) + v.float()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip, error_if_nonfinite=True)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, cfg)
        optimizer.step()
        optimizer.zero_grad()
        ema.update(model)

        if step % cfg.log_every == 0:
            count = max(float(running.pop("count")), 1)
            logs = {k: float(v) / (cfg.global_batch_size * cfg.log_every if k.endswith("loss") else count)
                    for k, v in running.items()}
            elapsed = time.time() - t0
            print(f"step {step}/{cfg.steps} | " + " | ".join(f"{k} {v:.4f}" for k, v in logs.items())
                  + f" | lr {lr_at(step, cfg):.2e} | grad_norm {float(grad_norm):.3f}"
                  + f" | {(elapsed - eval_seconds) / step:.3f}s/step | {elapsed / 3600:.2f} h, of which evaluation {eval_seconds / 3600:.2f}", flush=True)
            running = {}

        if step % cfg.eval_every == 0 or step == cfg.steps:
            t = time.time()
            with ema.applied(model):  # evaluate and save the EMA weights
                run_eval(step, final=step == cfg.steps)
                torch.save(model.state_dict(), os.path.join(cfg.checkpoint_dir, f"step_{step}.pt"))
            eval_seconds += time.time() - t

        if cfg.resume and step < cfg.steps:
            stop = cfg.stop_at > 0 and time.time() >= cfg.stop_at
            if stop or step % cfg.eval_every == 0 or time.time() - last_save >= 60 * cfg.save_every_min:
                save_state(step)
                last_save = time.time()
            if stop:
                print(f"[stop] the time is up: state saved after step {step} of {cfg.steps}", flush=True)
                return model
    elapsed = time.time() - t0
    print(f"[done] {cfg.steps} steps in {elapsed / 3600:.2f} h (training {(elapsed - eval_seconds) / 3600:.2f} h, "
          f"evaluation {eval_seconds / 3600:.2f} h)", flush=True)
    return model


if __name__ == "__main__":
    main()
