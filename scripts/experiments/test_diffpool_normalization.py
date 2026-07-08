#!/usr/bin/env python3
# KamiPan Lab 2026
"""Regression checks for dynamic-batch DiffPool normalization."""

import sys
from pathlib import Path

import torch
from torch_geometric.nn import DenseSAGEConv, dense_diff_pool


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_diffpool_behavior_attacks import (  # noqa: E402
    make_model_classes,
    reset_masked_batch_norm_statistics,
)


def first_masked_norm(model):
    return next(
        module
        for module in model.modules()
        if module.__class__.__name__ == "MaskedBatchNorm"
    )


def update(layer, rows, padded_rows=0):
    values = torch.full(
        (1, len(rows) + padded_rows, 64), 1_000_000.0, dtype=torch.float32
    )
    values[0, : len(rows)] = 0.0
    values[0, : len(rows), :2] = torch.tensor(rows, dtype=torch.float32)
    mask = torch.zeros((1, len(rows) + padded_rows), dtype=torch.bool)
    mask[0, : len(rows)] = True
    layer.train()
    return layer(values, mask)


def main():
    Model = make_model_classes(
        torch, torch.nn.functional, DenseSAGEConv, dense_diff_pool
    )
    model = Model()
    reset_masked_batch_norm_statistics(model)
    layer = first_masked_norm(model)

    # Empty address histories are represented by one padded row with a false
    # mask. They must not count as a normalization batch.
    layer.train()
    empty_output = layer(
        torch.zeros((1, 1, 64), dtype=torch.float32),
        torch.zeros((1, 1), dtype=torch.bool),
    )
    assert int(layer.norm.num_batches_tracked) == 0
    assert torch.all(empty_output == 0)

    # A singleton valid node must retain a gradient path without updating
    # running moments (ordinary BatchNorm cannot estimate its variance).
    singleton = torch.ones((1, 1, 64), dtype=torch.float32, requires_grad=True)
    singleton_output = layer(singleton, torch.ones((1, 1), dtype=torch.bool))
    singleton_output.sum().backward()
    assert singleton.grad is not None and torch.isfinite(singleton.grad).all()
    assert int(layer.norm.num_batches_tracked) == 0

    rows = [[1.0, 2.0], [3.0, 4.0], [5.0, 8.0], [9.0, 10.0]]
    output = update(layer, rows, padded_rows=3)

    assert int(layer.norm.num_batches_tracked) == 1
    assert torch.isfinite(layer.norm.running_mean).all()
    assert torch.isfinite(layer.norm.running_var).all()
    # Padding contains deliberately extreme values. It must neither affect
    # moments nor leak a nonzero representation into later layers.
    assert torch.all(output[0, len(rows) :] == 0)
    assert torch.allclose(
        layer.norm.running_mean[:2],
        torch.tensor([0.45, 0.60]),
        atol=1e-6,
    )

    layer.eval()
    probe = torch.zeros((1, 3, 64), dtype=torch.float32)
    probe[0, :2, :2] = torch.tensor([[2.0, 3.0], [7.0, 9.0]])
    mask = torch.tensor([[True, True, False]])
    evaluated = layer(probe, mask)
    assert torch.isfinite(evaluated).all()
    assert torch.all(evaluated[0, 2] == 0)

    # With an all-valid mask, masked arithmetic must match native BatchNorm.
    native_model = Model()
    masked_model = Model()
    masked_model.load_state_dict(native_model.state_dict())
    reset_masked_batch_norm_statistics(native_model)
    reset_masked_batch_norm_statistics(masked_model)
    native = first_masked_norm(native_model)
    masked = first_masked_norm(masked_model)
    native.train()
    masked.train()
    native_input = torch.randn((2, 3, 64), dtype=torch.float32, requires_grad=True)
    masked_input = native_input.detach().clone().requires_grad_(True)
    native_output = native(native_input, None)
    masked_output = masked(
        masked_input,
        torch.ones((2, 3), dtype=torch.bool),
    )
    assert torch.allclose(native_output, masked_output, atol=2e-6, rtol=1e-5)
    native_output.square().sum().backward()
    masked_output.square().sum().backward()
    assert torch.allclose(native_input.grad, masked_input.grad, atol=3e-6, rtol=1e-4)
    assert torch.allclose(
        native.norm.weight.grad,
        masked.norm.weight.grad,
        atol=5e-6,
        rtol=1e-5,
    )
    assert torch.allclose(
        native.norm.bias.grad,
        masked.norm.bias.grad,
        atol=3e-6,
        rtol=1e-5,
    )
    assert torch.allclose(
        native.norm.running_mean, masked.norm.running_mean, atol=1e-7
    )
    assert torch.allclose(
        native.norm.running_var, masked.norm.running_var, atol=2e-7
    )
    assert int(native.norm.num_batches_tracked) == int(
        masked.norm.num_batches_tracked
    ) == 1

    # Regression guard for the MPS slowdown: the masked forward graph must not
    # dispatch nonzero/item/local-scalar operations used by boolean indexing.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        masked(
            masked_input.detach(),
            torch.tensor([[True, True, False], [True, False, False]]),
        )
    operation_names = {event.key for event in profile.key_averages()}
    forbidden_fragments = ("nonzero", "item", "local_scalar")
    assert not any(
        fragment in operation
        for operation in operation_names
        for fragment in forbidden_fragments
    )
    print("DiffPool normalization regression checks passed")


if __name__ == "__main__":
    main()
