"""Fixes PipelineMixin.pipeline: some layers were computed by NOBODY.

Upstream bug (mlx-lm 0.31.3 AND the ds4 fork — both files are identical).
`pipeline()` distributes layers backwards (rank 0 = the LAST ones) and gives
one extra layer to the first `extra` ranks when the total is not
divisible. But it computes the bound with the `layers_per_rank` ALREADY incremented
for the current rank:

    layers_per_rank = len(self.layers) // self.pipeline_size
    extra = len(self.layers) - layers_per_rank * self.pipeline_size
    if self.pipeline_rank < extra:
        layers_per_rank += 1
    self.start_idx = (self.pipeline_size - self.pipeline_rank - 1) * layers_per_rank

The ranks then do not all have the same stride, the slices no longer line up,
and a gap appears between rank 0's slice and rank 1's. The model
still runs (no exception: the orphan layers are simply
absent on both sides) and produces fluent text — the failure is SILENT.

Verified at runtime on the real classes, 2026-08-03:
  * DeepSeek-V4-Flash, 43 layers / 2 ranks -> layer 21 never computed (42/43)
  * DeepSeek-V4-Pro,   61 layers / 5 ranks -> layers 48..51 never computed (57/61)
  * a divisible total (60/5) is correct — hence why it went
    unnoticed on models with a round layer count.

The fix chains the bounds cumulatively from the end, which
guarantees by construction: union of slices = all layers, and
empty intersection. Keeps the upstream convention (rank 0 = last layers),
so nothing else moves: the DSpark taps stay local to rank0 and the
send/recv direction is unchanged.
"""

from mlx_lm.models.pipeline import PipelineMixin


def _pipeline_fixed(self, group):
    self.pipeline_rank = group.rank()
    self.pipeline_size = group.size()
    n = len(self.layers)
    base, extra = divmod(n, self.pipeline_size)
    # Size of each rank: the first `extra` carry one more.
    sizes = [base + (1 if r < extra else 0) for r in range(self.pipeline_size)]
    # Rank 0 takes the final block, rank 1 the previous one, etc. By chaining the
    # bounds we can neither leave a gap nor overlap.
    end = n - sum(sizes[: self.pipeline_rank])
    start = end - sizes[self.pipeline_rank]
    self.start_idx = start
    self.end_idx = end
    self.layers = self.layers[: self.end_idx]
    self.layers[: self.start_idx] = [None] * self.start_idx


def apply_pipeline_split_fix() -> None:
    if getattr(PipelineMixin.pipeline, "_odyssai_split_fix", False):
        return
    # mlx-lm 0.32.2 ships the same chained bounds plus a `split` argument
    # (per-rank layer counts). Replacing it would drop that argument:
    # mistral_large4 passes the orchestrator's RAM split through it and died
    # on "_pipeline_fixed() takes 2 positional arguments" (2026-10-30).
    import inspect

    if "split" in inspect.signature(PipelineMixin.pipeline).parameters:
        return
    _pipeline_fixed._odyssai_split_fix = True
    PipelineMixin.pipeline = _pipeline_fixed
