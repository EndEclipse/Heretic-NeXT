# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import torch
import torch.linalg as LA

from heretic.modifiers.ara import effective_row_norms_lowrank


def _dense_output(good_input, W_base, bias, A, B, W_row_norms, preserve):
    # Reference: build the dense effective weight, multiply, then add the bias.
    W_eff = W_base + (B @ A)
    if preserve:
        W_eff = torch.nn.functional.normalize(W_eff, p=2, dim=1) * W_row_norms
    out = good_input @ W_eff.T
    return out if bias is None else out + bias


def _lowrank_output(good_input, W_base, bias, A, B, W_row_norms, preserve):
    # The reformulation used by ARA.modify_model: the base product (computed once,
    # independent of the adapter) plus the rank-r update, rescaled per output row,
    # then the bias.
    product = good_input @ W_base.T
    out = product + (good_input @ A.T) @ B.T
    if preserve:
        eff_row_norms = LA.vector_norm(W_base + (B @ A), dim=1)
        out = out * (W_row_norms.squeeze(1) / eff_row_norms)
    return out if bias is None else out + bias


def _lowrank_output_fast_norms(good_input, W_base, bias, A, B, W_row_norms, preserve):
    # Like _lowrank_output, but with the effective row norms computed via
    # the low-rank decomposition (the fast_row_norms setting).
    product = good_input @ W_base.T
    out = product + (good_input @ A.T) @ B.T
    if preserve:
        eff_row_norms = effective_row_norms_lowrank(W_base, A, B, W_row_norms)
        out = out * (W_row_norms.squeeze(1) / eff_row_norms)
    return out if bias is None else out + bias


class LowRankEquivalenceTests(unittest.TestCase):
    def _check(self, preserve: bool, with_bias: bool = False) -> None:
        torch.manual_seed(0)
        d_out, d_in, r, n = 128, 320, 8, 40
        W_base = torch.randn(d_out, d_in, dtype=torch.float64)
        A = torch.randn(r, d_in, dtype=torch.float64) * 0.01
        B = torch.randn(d_out, r, dtype=torch.float64) * 0.01
        good_input = torch.randn(n, d_in, dtype=torch.float64)
        bias = torch.randn(d_out, dtype=torch.float64) if with_bias else None
        W_row_norms = LA.vector_norm(W_base, dim=1, keepdim=True)

        dense = _dense_output(good_input, W_base, bias, A, B, W_row_norms, preserve)
        lowrank = _lowrank_output(good_input, W_base, bias, A, B, W_row_norms, preserve)
        self.assertTrue(
            torch.allclose(dense, lowrank, rtol=1e-9, atol=1e-9),
            msg=f"max abs diff = {(dense - lowrank).abs().max().item():.2e}",
        )

    def test_equivalent_without_row_normalization(self) -> None:
        self._check(preserve=False)

    def test_equivalent_with_row_normalization(self) -> None:
        self._check(preserve=True)

    def test_equivalent_with_bias(self) -> None:
        self._check(preserve=False, with_bias=True)

    def test_equivalent_with_bias_and_row_normalization(self) -> None:
        self._check(preserve=True, with_bias=True)

    def test_equivalent_with_fast_row_norms(self) -> None:
        torch.manual_seed(0)
        d_out, d_in, r, n = 128, 320, 8, 40
        W_base = torch.randn(d_out, d_in, dtype=torch.float64)
        A = torch.randn(r, d_in, dtype=torch.float64) * 0.01
        B = torch.randn(d_out, r, dtype=torch.float64) * 0.01
        good_input = torch.randn(n, d_in, dtype=torch.float64)
        W_row_norms = LA.vector_norm(W_base, dim=1, keepdim=True)

        dense = _dense_output(good_input, W_base, None, A, B, W_row_norms, True)
        fast = _lowrank_output_fast_norms(
            good_input, W_base, None, A, B, W_row_norms, True
        )
        self.assertTrue(
            torch.allclose(dense, fast, rtol=1e-9, atol=1e-9),
            msg=f"max abs diff = {(dense - fast).abs().max().item():.2e}",
        )

    def test_fast_row_norms_match_dense_norms(self) -> None:
        torch.manual_seed(0)
        d_out, d_in, r = 128, 320, 8
        W_base = torch.randn(d_out, d_in, dtype=torch.float64)
        A = torch.randn(r, d_in, dtype=torch.float64) * 0.01
        B = torch.randn(d_out, r, dtype=torch.float64) * 0.01
        W_row_norms = LA.vector_norm(W_base, dim=1, keepdim=True)

        dense = LA.vector_norm(W_base + (B @ A), dim=1)
        decomposed = effective_row_norms_lowrank(W_base, A, B, W_row_norms)
        self.assertTrue(
            torch.allclose(dense, decomposed, rtol=1e-9, atol=1e-12),
            msg=f"max abs diff = {(dense - decomposed).abs().max().item():.2e}",
        )

    def test_fast_row_norms_are_differentiable(self) -> None:
        # The decomposed path is evaluated inside the L-BFGS closure, so it
        # must remain differentiable with respect to A and B.
        A = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
        B = torch.randn(32, 4, dtype=torch.float64, requires_grad=True)
        W_base = torch.randn(32, 16, dtype=torch.float64)
        W_row_norms = LA.vector_norm(W_base, dim=1, keepdim=True)

        norms = effective_row_norms_lowrank(W_base, A, B, W_row_norms)
        norms.sum().backward()

        self.assertIsNotNone(A.grad)
        self.assertIsNotNone(B.grad)
        A_grad = A.grad
        B_grad = B.grad
        assert A_grad is not None and B_grad is not None
        self.assertTrue(torch.isfinite(A_grad).all())
        self.assertTrue(torch.isfinite(B_grad).all())

    def test_ridge_frobenius_lowrank_matches_dense(self) -> None:
        # The ridge_regularization penalty computes ||B @ A||_F^2 in low-rank
        # form to avoid materializing B @ A; it must equal the dense formula.
        torch.manual_seed(0)
        d_out, d_in, r = 64, 96, 6
        A = torch.randn(r, d_in, dtype=torch.float64)
        B = torch.randn(d_out, r, dtype=torch.float64)

        dense = ((B @ A) ** 2).sum() / (d_out * d_in)
        lowrank = ((B @ (A @ A.T)) * B).sum() / (d_out * d_in)
        self.assertTrue(
            torch.allclose(dense, lowrank, rtol=1e-9, atol=1e-12),
            msg=f"max abs diff = {(dense - lowrank).abs().max().item():.2e}",
        )


if __name__ == "__main__":
    unittest.main() 
