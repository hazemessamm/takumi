# Differing timesteps in one MultiCorruptor

How `MultiCorruptor` weights the diffusion loss when one modality determines
another (codons determine proteins) and the modalities may sit at different
timesteps. It covers why the plain weights are wrong, the rule that fixes
them, how the code applies it, and what is still open.

## Setup

`MultiCorruptor({"proteins": ..., "codons": ...}, "codons->proteins")`
corrupts both sequences, which are aligned by position. Each codon translates
to exactly one amino acid, so a visible codon next to a masked amino acid
would hand the model the answer. To prevent that:

- each modality first selects positions on its own, at its own rate;
- then every eligible codon whose protein is labelled is **forced** to the
  mask token.

So a codon can be masked for either of two reasons: its own selection picked
it, or its protein is masked. Both can be true at once.

## The problem

Take a linear schedule, with codons at `t_c = 0.1` and proteins at
`t_p = 0.5`. The codons' own selection masks 10% of codons. Forcing adds the
codons under the half of the proteins that are masked. In total, about
`1 − 0.9 × 0.5 = 55%` of codons end up masked, yet every one of them would get
the codon weight `1/0.1 = 10`.

The codons' timestep should stay 0.1, because it still describes their own
selection correctly. What's wrong is the weight on forced codons.

## What a weight is

The docstring of `MaskSchedule.discrete_elbo_weight` in
[schedules.py](takumi/masking/schedules.py) says:

> `(p(i) - p(i-1)) / p(i)` is the probability that a token masked at step `i`
> was still clean at step `i - 1`: the chance it is the one revealed when
> undoing that step.

The weight is that chance times `total`, the number of steps. Since `total`
scales every token equally, the reasoning below uses the chance alone. In
short, **a masked token's weight is the chance it is revealed when one step is
undone.**

## Worked example

Use a linear schedule with `total = 10`, at step 5. Then `p(5) = 0.5` and
`p(4) = 0.4`.

**A plain token.** It is revealed when undoing step 5 with chance
`(0.5 − 0.4) / 0.5 = 0.2`. Its weight is `10 × 0.2 = 2`, which is what
`LinearSchedule().discrete_elbo_weight(5, 10)` returns.

**A codon whose protein is masked at step 5.** The codon is revealed only if
both of these happen:

1. The protein is revealed, with chance 0.2. While the protein is masked, the
   codon must stay masked.
2. The codon's own selection is not active at step 4, with chance
   `1 − 0.4 = 0.6`. Otherwise the codon stays masked by its own selection.

| Protein at step 4 | Codon's own selection at step 4 | Chance | Codon at step 4 |
|---|---|---|---|
| still masked | either | 0.8 | masked, still forced |
| revealed | active | 0.2 × 0.4 = 0.08 | masked by its own selection |
| revealed | not active | 0.2 × 0.6 = 0.12 | **revealed** |

So the codon is revealed with chance 0.12, and its weight is
`10 × 0.12 = 1.2`. The plain weight of 2 would wrongly count the 0.08 row as a
reveal.

Why use the plain chance 0.4 for the codon's own selection? It is a separate
random draw from the protein's. At step 5 the forcing hides whether it is
active, so all we know is its ordinary chance at step 4, `p_c(4) = 0.4`.

**A codon whose protein is visible at step 5.** Masking only grows with the
step number, so a protein visible at step 5 is still visible at step 4. The
codon behaves like a plain token: chance 0.2, weight 2, unchanged.

## The rule

| Position | Discrete time | Continuous time | Linear, continuous |
|---|---|---|---|
| masked protein | `w_p` | `w_p` | `1/t_p` |
| codon masked, protein visible | `w_c` | `w_c` | `1/t_c` |
| codon under a masked protein | `w_p × (1 − p_c(i − 1))` | `w_p × (1 − p_c(t))` | `(1 − t_c) × 1/t_p` |

Here `w` is each modality's usual weight at its own timestep, and `p_c` is
the codons' masking rate. In continuous time the steps are infinitely small,
so "one step earlier" is the same as "now".

With `t_p = 0.5` and `t_c = 0.1` on a linear schedule in continuous time:

- a masked protein gets weight 2;
- a codon masked on its own gets 10;
- a codon under a masked protein gets `(1 − 0.1) × 2 = 1.8`.

For MLM rates, which have no timesteps, nothing changes: every weight is 1.

### Chains and branches

The same reasoning gives a product for a chain like `dna->mrna->proteins`, or
for a modality that determines several others. Take a labelled token of
modality `m` at some position. Look at `m` and at every modality it
determines at that position, directly or through others. Each one contributes
a factor:

- **Labelled, with nothing labelled below it** (a **sink**): its own reveal
  chance, i.e. its weight.
- **Labelled, with something labelled below it:** `1 −` its rate one step
  earlier.
- **Unlabelled:** 1.

With two modalities this gives exactly the table above. In continuous time,
two sinks can't be revealed at the same instant, so a token with more than
one sink below it gets weight 0.

## Choosing timesteps

| What you pass | Proteins | Codons | What the loss is |
|---|---|---|---|
| one shared `timestep` | `t` | `t` | the exact joint ELBO |
| `{"proteins": 0, "codons": t}` | never masked | `t` | the exact ELBO of codons given the protein (codon optimization) |
| `{"proteins": t, "codons": total}` | `t` | all masked | protein weights are exact; see the open issue for codons |
| any other pair `{t_p, t_c}` | `t_p` | `t_c` | each weight is the reveal chance for a step where both modalities step back together, so there is no single exact bound |

- `ScheduleRate` takes either one shared value or a dict per modality. Each
  value is a scalar or one value per row.
- Linked modalities that use `UniformTimestepRate` always share one `t` per
  row, and `timestep` is ignored for them. Use `ScheduleRate` to give them
  separate timesteps.
- To choose per row at random whether the timesteps are shared, build the dict
  in the training loop:

```python
t_p = rng.integers(1, total + 1, B)   # discrete steps 1..total
t_c = rng.integers(1, total + 1, B)
share = rng.random(B) < 0.5           # rows that share one timestep
t_c = np.where(share, t_p, t_c)
out = corruptor(seqs, timestep={"proteins": t_p, "codons": t_c})
```

## How `MultiCorruptor` applies it

In [multi_corruptor.py](takumi/masking/multi_corruptor.py), `__call__` runs
four stages:

1. **Rates.** Each linked group of modalities (a connected component of the
   dependency graph) draws its rates. Groups that use `UniformTimestepRate`
   draw one shared `t` per row. Groups that use `ScheduleRate` use the
   `timestep` you pass.
2. **Selection and forcing.** Each modality selects positions on its own.
   Forcing then runs in `self.order`, determined modalities first, and fills
   in `forced` and `labelled`.
3. **Weights.** MLM groups get ones. Diffusion groups get the product rule
   above:
   - in discrete time, `p(i − 1)` comes from each modality's own schedule;
   - in continuous time, the rate comes from `draw.rate`;
   - unlabelled positions get weight 0.
4. **Corruption.** `corrupt_positions` runs with `forced`, then `_to_result`
   packages the result.

At construction, `_classify_component` checks that each linked diffusion group
meets the rule's assumptions:

- `MaskOnly` corruption;
- `Bernoulli` selection, or `FocusBiased` with no focus mask;
- either every modality on `ScheduleRate` with the same `time` and
  `total_timesteps`, or every modality on `UniformTimestepRate`.

Focus masks on linked diffusion modalities are rejected when the corruptor is
called.

## Verification

Over a whole generation, every token is revealed exactly once. So when `t` is
drawn uniformly, each token's weight (0 when unlabelled) should average to 1.

Here is what the current code gives, for proteins and codons with
`codons->proteins`, `Bernoulli` selection and `MaskOnly` corruption:

| Case | Proteins | Codons |
|---|---|---|
| discrete, linear, shared `t` | 1.000 | 1.000 |
| discrete, cosine, shared `t` | 1.001 | 1.000 |
| continuous, linear, shared `t` | 1.000 | 1.000 |
| continuous, cosine, shared `t` | 1.001 | 1.000 |
| discrete, proteins at 0 | 0.000 | 0.999 |
| discrete, codons at `total` | 1.000 | **0.551** |

The last row is the open issue below. None of these checks are in the test
suite yet.

## Open issue: codons at the final step

The class docstring says the weights are an exact ELBO for "marginal
(`t_source = T`)" draws. The protein weights are. The codons, though, still
get weight: 0.55 per codon on average, with a discrete linear schedule.

That codon weight comes from two places:

- **Codons under a masked protein:** `w_p × (1 − p_c(T − 1))`. In discrete
  time this isn't 0, because `p_c(T − 1) < 1`.
- **Codons over a visible protein:** the codon's own weight at `T`, in both
  discrete and continuous time.

Under the "both modalities step back together" reading used for other
timestep pairs, these are the correct reveal chances. But when a row is meant
to train protein generation on its own, its codons should carry no loss. Only
the caller knows which kind of row it is, so it's up to the caller to drop
the codon loss for those rows. The docstring claim should be corrected too.

## Next steps

1. Decide how marginal rows are handled: drop the codon loss in the training
   loop, or add a flag on the call. Then correct the docstring.
2. Turn the verification table into tests: discrete and continuous, linear
   and cosine, shared `t`, and the conditional case.
3. Optional: add a `share_timestep` probability to the corruptor, if building
   the timestep dict in every training loop gets repetitive.
