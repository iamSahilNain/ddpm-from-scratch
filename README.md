# DDPM from scratch

A denoising diffusion probabilistic model ([Ho et al., 2020](https://arxiv.org/abs/2006.11239))
trained on MNIST in plain PyTorch. No `diffusers`, no generative-model libraries:
the noise schedule, the forward process, the training objective and the sampler
are written out by hand in [`diffusion.py`](diffusion.py).

![64 samples from the trained model, generated from pure noise](assets/samples.png)

*64 samples, 1,000 reverse steps each, from the EMA weights after 8 epochs
(`python sample.py --checkpoint runs/mnist/checkpoints/last.pt -n 64 --seed 0`).*

## Results

| | |
| --- | --- |
| Model | UNet, 1.83M parameters (`--base-channels 32`), self-attention at 14×14 and 7×7 |
| Training | 8 epochs on MNIST, batch 128, AdamW 2e-4, EMA 0.999, 1,000 timesteps, linear schedule |
| Time | 38 minutes on an Apple M-series GPU (MPS) |
| Loss | 0.102 at step 50 → 0.025 (mean of the last 500 steps) |
| Tests | 107 collected: 105 pass, 2 skip by design |

Most samples are clean digits after 8 epochs at this width; a minority are
malformed, which is what more epochs and the full-width model (7.28M parameters)
are for.

The forward process, four test digits noised from `t = 0` to `t = 999`:

![Forward process strip](assets/forward_process.png)

Training loss, per logged step and as a running mean:

![Training loss curve](assets/loss_curve.png)

## How it works

Four functions in [`diffusion.py`](diffusion.py) are the model:

1. **`make_beta_schedule(kind, timesteps)`**: the variance schedule. Linear
   (Ho et al.) and cosine (Nichol & Dhariwal, 2021).
2. **`q_sample(x0, t, noise)`**: the closed-form forward marginal, jumping from a
   clean image to any timestep in one step:
   `x_t = sqrt(ᾱ_t)·x_0 + sqrt(1 − ᾱ_t)·ε`.
3. **`p_losses(model, x0, t)`**: the simplified objective, mean squared error
   between the true noise and the network's prediction of it.
4. **`p_sample_loop(model, shape)`**: ancestral sampling from `x_T ~ N(0, I)`
   down to `x_0`.

Design decisions worth knowing:

- **Posterior variance.** The reverse step uses the exact forward posterior
  variance `β̃_t = β_t(1 − ᾱ_{t−1})/(1 − ᾱ_t)` rather than `β_t`. Ho et al.
  report the two performing about equally; `β̃_t` is exactly zero at `t = 0`, so
  "add no noise on the last step" falls out of the algebra instead of being a
  special case. The loop still branches on `t > 0`, so a wasted draw never
  advances the RNG stream.
- **Precision.** The derived quantities (`ᾱ`, its square roots, the posterior
  variance) are computed once in float64 on the CPU and cached per
  `(kind, timesteps, device, dtype)`. Square roots are taken before the cast:
  the cosine schedule's final `ᾱ` of 2.4e-09 flushes to zero in float16, while
  its square root of 4.9e-05 survives.
- **Indexing.** Timesteps are zero-indexed throughout: `t = 0` is the gentlest
  noising step and `t = T − 1` the last.
- **Timestep conditioning.** Residual blocks apply a learned scale and shift
  *after* group norm (AdaGN, Dhariwal & Nichol 2021) instead of adding the
  embedding before it. A per-channel constant added before a normalisation layer
  is partly removed by that layer; with one channel per group it is removed
  exactly and the network becomes silently unconditional, training to a
  plausible loss while sampling noise. `test_the_timestep_actually_changes_the_output`
  guards this, and `_group_norm` enforces at least four channels per group.

## Testing

```bash
pytest                    # full suite, about two minutes
pytest -m "not slow"      # 88 fast tests, about 4 seconds
```

The suite goes past shapes and finiteness:

- **Behavioural tests** (`test_schedule.py`, `test_q_sample.py`): `ᾱ` falls
  monotonically from near one to near zero; the first noising step barely
  changes an image, the last is standard Gaussian, and correlation with the
  clean image decreases in between.
- **Derived tests** (`test_derived.py`): recompute the closed forms in float64
  and cross-check the folded reverse step against Ho et al. eq. 7 written out
  the long way, so a folding error cannot be copied into the reference. In
  float64 the two routes agree to 5.8e-13 against a 1e-9 tolerance, while the
  subtlest real bug measured differs by 1.5e-04.
- **Mutation testing** was used to find what each file actually catches. For
  example, `mean = ᾱ` instead of `sqrt(ᾱ)`, a `+1` index shift and a mismatched
  schedule all pass the behavioural tests and all fail `test_derived.py`; the
  N(0, I) sampling oracle in `test_sampling.py` catches sign and scale errors but
  none of seven swapped-alpha and off-by-one mutants. The limits are documented in the test files
  rather than hidden.
- **Overfit test** (`test_overfit.py`): loss on a fixed batch of eight drops
  from about 1.0 to under 0.25.

## Usage

```bash
pip install -r requirements.txt

python train.py --base-channels 32 --epochs 8          # the run above
python train.py --resume runs/mnist/checkpoints/last.pt
python sample.py --checkpoint runs/mnist/checkpoints/last.pt -n 64 --forward-grid
```

`train.py` writes `checkpoints/` (rolling `last.pt` plus one per epoch),
`logs/loss.csv`, `samples/` and the resolved `config.json` under `runs/mnist/`.
Mixed precision is used on CUDA only. Resuming restores the optimiser, EMA and
RNG state, so the noise stream continues instead of replaying; `--epochs` is an
absolute target, and changing `--lr` or `--ema-decay` on resume is refused.
Sampling uses the EMA weights by default.

Cost at the default width (7.28M parameters): about 1.6 s per step on an
M-series GPU, roughly 12 minutes per epoch, and 117 MB per checkpoint.
`--base-channels 32` is the setting to start with.

## Layout

```
diffusion.py   schedules, forward marginal, objective, ancestral sampler
model.py       UNet, sinusoidal timestep embedding, AdaGN residual blocks, attention
data.py        MNIST scaled to [-1, 1], plus a synthetic batch for tests
train.py       training loop, EMA, AMP, checkpoint/resume, CSV logging
sample.py      generate from a checkpoint
viz.py         image grids, forward-process strip, loss curve
tests/         pytest suite (107 tests)
assets/        figures in this README
NOTES.md       build log: what broke and how it was fixed
```

## References

- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models*, 2020. arXiv:2006.11239.
- Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models*, 2021. arXiv:2102.09672.
- Dhariwal, Nichol. *Diffusion Models Beat GANs on Image Synthesis*, 2021. arXiv:2105.05233.
