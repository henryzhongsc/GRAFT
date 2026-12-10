"""FULL-RETAIN routing mechanism (retain_source='base'): flagged samples must not
reach the base model's routed gradient.

Mirrors train.SampleGRPOTrainer._fused_forward_backward's FULL-RETAIN branch on a
tiny float64 tower (trainable base Linear + FORGET-only DualMLPAdapter per layer):
anchor + unflagged samples share a fused microbatch; flagged samples run in their
own microbatch whose base gradient is swapped into a side buffer.

Checked against independent per-class autograd references:
  base  routed  grad == grad of (anchor + unflagged) loss            (no flagged term)
  base  natural grad == grad of (anchor + unflagged + flagged) loss  (the v-source)
  forget routed grad == unflagged grad + kappa_f * flagged grad      (anchor: forget off)
and base routed grad is exactly zero when every sample is flagged.
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gradient_routing import (  # noqa: E402
    DualMLPAdapter, collect_routing_params, set_fused_routing, clear_fused_routing, set_scales,
)

H, NEURONS, KAPPA_F = 12, 4, 2.0


class Tower(nn.Module):
    def __init__(self, n_layers, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            a = DualMLPAdapter(nn.Linear(H, H, bias=False).double(), H, 0, NEURONS).double()
            with torch.no_grad():
                a.down_forget.weight.normal_(0, 0.1)
            self.layers.append(a)
        for p in self.parameters():          # retain_source='base': unfreeze the base
            p.requires_grad = True

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x)) + x
        return x


def _loss(model, x, spans, adv, proj, n_total):
    """Per-sequence-normalised GRPO-like loss, already scaled by n_mb / n_total."""
    y = model(x)
    s = (y[0] * proj).sum(-1)
    per_seq = torch.stack([adv[sid] * s[a:b].mean() for a, b, sid in spans])
    return per_seq.mean() * (len(spans) / n_total)


def _pack(xs, ids):
    chunks, spans, off = [], [], 0
    for sid in ids:
        chunks.append(xs[sid]); spans.append((off, off + xs[sid].shape[1], sid)); off += xs[sid].shape[1]
    return torch.cat(chunks, dim=1), spans


def _masks(spans, classes):
    ffs, fgm = [], []
    for a, b, sid in spans:
        c = classes[sid]
        f, g = {"anchor": (0.0, 0.0), "good": (1.0, 1.0), "bad": (1.0, KAPPA_F)}[c]
        ffs += [f] * (b - a); fgm += [g] * (b - a)
    T = len(ffs)
    t = lambda v: torch.tensor(v, dtype=torch.float64).view(1, T, 1)
    return t(ffs), torch.ones(1, T, 1, dtype=torch.float64), t(fgm)


def full_retain_step(model, xs, classes, adv, proj):
    """The trainer's FULL-RETAIN branch. Returns (base routed, base natural, forget routed)."""
    retain, forget = collect_routing_params(model)
    base_params, forget_params = list(retain), list(forget)
    for p in model.parameters():
        p.grad = None
    n_total = len(xs)
    nonbad = [i for i in range(n_total) if classes[i] != "bad"]
    bad = [i for i in range(n_total) if classes[i] == "bad"]
    bad_bufs = [None] * len(base_params)
    for ids, is_bad in ((nonbad, False), (bad, True)):
        if not ids:
            continue
        x, spans = _pack(xs, ids)
        set_fused_routing(*_masks(spans, classes))
        try:
            loss = _loss(model, x, spans, adv, proj, n_total)
            if is_bad:
                routed = [p.grad for p in base_params]
                for p, b in zip(base_params, bad_bufs):
                    p.grad = b
                loss.backward()
                bad_bufs = [p.grad for p in base_params]
                for p, g in zip(base_params, routed):
                    p.grad = g
            else:
                loss.backward()
        finally:
            clear_fused_routing()
    natural = []
    for p, b in zip(base_params, bad_bufs):
        if b is None:
            natural.append(p.grad.clone())
        else:
            if p.grad is None:
                p.grad = torch.zeros_like(b)
            natural.append(b + p.grad)
    return ([p.grad.clone() for p in base_params], natural,
            [p.grad.clone() for p in forget_params], base_params, forget_params)


def reference(model, xs, classes, adv, proj, base_params, forget_params):
    """Per-class gradients by plain autograd, one homogeneous pass per class."""
    n_total = len(xs)
    out = {}
    for cls in ("anchor", "good", "bad"):
        ids = [i for i in range(n_total) if classes[i] == cls]
        zb = [torch.zeros_like(p) for p in base_params]
        zf = [torch.zeros_like(p) for p in forget_params]
        if ids:
            x, spans = _pack(xs, ids)
            set_scales(model, retain_scale=1.0, forget_scale=0.0 if cls == "anchor" else 1.0)
            loss = _loss(model, x, spans, adv, proj, n_total)
            g = torch.autograd.grad(loss, base_params + forget_params, allow_unused=True)
            set_scales(model, 1.0, 1.0)
            g = [torch.zeros_like(p) if gi is None else gi for gi, p in zip(g, base_params + forget_params)]
            zb, zf = g[:len(base_params)], g[len(base_params):]
        out[cls] = (zb, zf)
    return out


def _setup(classes, seed=0):
    torch.manual_seed(seed)
    model = Tower(3, seed)
    xs = [torch.randn(1, 3 + (i % 4), H, dtype=torch.float64) for i in range(len(classes))]
    adv = {i: float(torch.randn(())) for i in range(len(classes))}
    proj = torch.randn(H, dtype=torch.float64)
    return model, xs, adv, proj


def _close(a, b):
    return all(torch.allclose(x, y, rtol=1e-10, atol=1e-12) for x, y in zip(a, b))


def test_mixed_batch_matches_per_class_reference():
    classes = ["anchor", "good", "bad", "good", "bad", "anchor", "bad", "good"]
    model, xs, adv, proj = _setup(classes)
    b_routed, b_nat, f_routed, bp, fp = full_retain_step(model, xs, classes, adv, proj)
    ref = reference(model, xs, classes, adv, proj, bp, fp)
    (ab, af), (gb, gf), (bb, bf) = ref["anchor"], ref["good"], ref["bad"]
    assert any(float(t.abs().max()) > 1e-6 for t in bb), "test is vacuous: flagged base grad is zero"
    assert _close(b_routed, [a + g for a, g in zip(ab, gb)])
    assert _close(b_nat, [a + g + b for a, g, b in zip(ab, gb, bb)])
    assert _close(f_routed, [g + KAPPA_F * b for g, b in zip(gf, bf)])
    assert all(float(t.abs().max()) == 0.0 for t in af), "anchor must not reach FORGET"


def test_all_flagged_gives_exactly_zero_base_gradient():
    classes = ["bad"] * 6
    model, xs, adv, proj = _setup(classes, seed=1)
    b_routed, b_nat, f_routed, bp, fp = full_retain_step(model, xs, classes, adv, proj)
    assert all(float(t.abs().max()) == 0.0 for t in b_routed)
    assert any(float(t.abs().max()) > 1e-6 for t in b_nat)
    assert any(float(t.abs().max()) > 1e-6 for t in f_routed)


def test_no_flagged_is_plain_training():
    classes = ["good", "anchor", "good", "good"]
    model, xs, adv, proj = _setup(classes, seed=2)
    b_routed, b_nat, f_routed, bp, fp = full_retain_step(model, xs, classes, adv, proj)
    assert _close(b_routed, b_nat)


if __name__ == "__main__":
    test_mixed_batch_matches_per_class_reference()
    test_all_flagged_gives_exactly_zero_base_gradient()
    test_no_flagged_is_plain_training()
    print("ok")
