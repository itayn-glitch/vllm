# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only regression tests for the tree-MTP base pieces.

The attention modules pull in triton/platform deps at import time, so the
pure functions under test are extracted from their source files via ast and
exec'd; vllm/v1/spec_decode/tree.py is pure torch and loaded via importlib.
"""

import ast
import importlib.util
import math
import pathlib

import pytest
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
UNIFIED_ATTN_PATH = (
    REPO_ROOT / "vllm" / "v1" / "attention" / "ops" / "triton_unified_attention.py"
)
TRITON_ATTN_PATH = (
    REPO_ROOT / "vllm" / "v1" / "attention" / "backends" / "triton_attn.py"
)
TREE_PATH = REPO_ROOT / "vllm" / "v1" / "spec_decode" / "tree.py"
ENVS_PATH = REPO_ROOT / "vllm" / "envs.py"


def _extract_function(path: pathlib.Path, name: str):
    """Extract a module-level pure function from a source file via ast."""
    source = path.read_text()
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns: dict = {}
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)
            return ns[name]
    raise AssertionError(f"{name} not found in {path}")


def _load_tree_module():
    spec = importlib.util.spec_from_file_location("tree_mtp_tree", TREE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


can_use_small_q_3d_verifier = _extract_function(
    UNIFIED_ATTN_PATH, "can_use_small_q_3d_verifier"
)
compute_small_q_3d_scratch_rows = _extract_function(
    TRITON_ATTN_PATH, "compute_small_q_3d_scratch_rows"
)
tree_mod = _load_tree_module()
TreeShape = tree_mod.TreeShape
build_qq_bias = tree_mod.build_qq_bias
tree_greedy_accept = tree_mod.tree_greedy_accept


class TestSmallQ3dCap:
    def _call(self, q, rows=1024, **kwargs):
        return can_use_small_q_3d_verifier(
            enabled=True,
            max_seqlen_q=q,
            num_query_tokens=q,
            softmax_segm_rows=rows,
            **kwargs,
        )

    def test_default_cap_boundary(self):
        assert self._call(8) is True
        assert self._call(9) is False

    def test_cap_25_boundary(self):
        assert self._call(25, max_q_cap=25) is True
        assert self._call(26, max_q_cap=25) is False

    def test_q1_always_false(self):
        assert self._call(1) is False
        assert self._call(1, max_q_cap=25) is False

    def test_env_default_is_8(self):
        source = ENVS_PATH.read_text()
        assert 'os.getenv("VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_MAX_Q", "8")' in source


class TestScratchRows:
    def test_tree_mtp_verify_rows(self):
        # widths [6,6,6,6] -> 24 spec tokens, 25 query rows per sequence.
        rows = compute_small_q_3d_scratch_rows(
            seq_threshold_3d=32, env_rows=0, max_num_seqs=24, num_spec=24
        )
        assert rows >= 24 * (24 + 1) == 600

    def test_floors_still_apply(self):
        assert (
            compute_small_q_3d_scratch_rows(
                seq_threshold_3d=32, env_rows=0, max_num_seqs=1, num_spec=0
            )
            == 32
        )
        assert (
            compute_small_q_3d_scratch_rows(
                seq_threshold_3d=32, env_rows=4096, max_num_seqs=24, num_spec=24
            )
            == 4096
        )


class TestTreeShape:
    def test_widths_6666(self):
        shape = TreeShape.from_str("6,6,6,6")
        assert shape.widths == [6, 6, 6, 6]
        assert shape.num_levels == 4
        assert shape.num_nodes == 24
        assert shape.num_rows == 25
        assert shape.level_row_start == [1, 7, 13, 19]
        expected_depths = [0] + [1] * 6 + [2] * 6 + [3] * 6 + [4] * 6
        assert shape.depths.tolist() == expected_depths
        assert torch.equal(shape.position_offsets, shape.depths)


def _make_parents_22(parent_l1: list[int]) -> torch.Tensor:
    """Parents for shape [2,2]: nodes 0,1 (rows 1,2) have parent 0 (root);
    nodes 2,3 (rows 3,4) have the given level-0 parent rows."""
    return torch.tensor([[0, 0] + parent_l1], dtype=torch.int32)


class TestBuildQQBias:
    def test_exact_pattern_b2_different_parents(self):
        shape = TreeShape([2, 2])
        assert shape.num_rows == 5
        # seq 0: rows 3,4 both children of row 1
        # seq 1: row 3 child of row 1, row 4 child of row 2
        parents = torch.cat(
            [_make_parents_22([1, 1]), _make_parents_22([1, 2])], dim=0
        )
        bias = build_qq_bias(parents, shape, torch.float32, torch.device("cpu"))
        assert bias.shape == (2 * 5, 5)

        ninf = float("-inf")
        expected_seq0 = [
            [0.0, ninf, ninf, ninf, ninf],  # root sees only itself
            [0.0, 0.0, ninf, ninf, ninf],
            [0.0, ninf, 0.0, ninf, ninf],
            [0.0, 0.0, ninf, 0.0, ninf],  # row 3: root, row 1, self
            [0.0, 0.0, ninf, ninf, 0.0],  # row 4: root, row 1, self
        ]
        expected_seq1 = [
            [0.0, ninf, ninf, ninf, ninf],
            [0.0, 0.0, ninf, ninf, ninf],
            [0.0, ninf, 0.0, ninf, ninf],
            [0.0, 0.0, ninf, 0.0, ninf],  # row 3: root, row 1, self
            [0.0, ninf, 0.0, ninf, 0.0],  # row 4: root, row 2, self
        ]
        assert bias[0:5].tolist() == expected_seq0
        assert bias[5:10].tolist() == expected_seq1

    def test_ancestor_or_self_invariant(self):
        shape = TreeShape([2, 2])
        parents = torch.cat(
            [_make_parents_22([2, 2]), _make_parents_22([2, 1])], dim=0
        )
        bias = build_qq_bias(parents, shape, torch.float32, torch.device("cpu"))
        for b in range(2):
            table = bias[b * 5 : (b + 1) * 5]
            # Root row sees only itself.
            assert table[0, 0] == 0.0
            assert all(math.isinf(table[0, j]) for j in range(1, 5))
            for row in range(1, 5):
                # Ancestor chain of `row`: walk parents up to the root.
                ancestors = {row}
                cur = row
                while cur != 0:
                    cur = int(parents[b, cur - 1])
                    ancestors.add(cur)
                visible = {j for j in range(5) if table[row, j] == 0.0}
                assert visible == ancestors, (b, row, visible, ancestors)


class TestTreeGreedyAccept:
    """Shape [2,2]. Node rows: 1,2 = level 0 (children of root);
    rows 3,4 = level 1."""

    def _shape(self):
        return TreeShape([2, 2])

    def test_full_path_accepted(self):
        shape = self._shape()
        parents = _make_parents_22([1, 1])  # rows 3,4 children of row 1
        node_tokens = torch.tensor([[10, 11, 20, 21]])  # rows 1..4
        # argmax(root)=10 -> accept row 1; argmax(row1)=21 -> accept row 4;
        # argmax(row4)=99 is the bonus.
        argmax_rows = torch.tensor([[10, 21, 7, 8, 99]])
        acc, path, emitted = tree_greedy_accept(
            argmax_rows, node_tokens, parents, shape
        )
        assert acc.tolist() == [2]
        assert path.tolist() == [[1, 4]]
        # Non-speculative greedy would emit argmax(root)=10, then argmax
        # after 10 (=row1 ctx) = 21, then argmax after 21 (=row4 ctx) = 99.
        assert emitted.tolist() == [[10, 21, 99]]

    def test_break_at_level0(self):
        shape = self._shape()
        parents = _make_parents_22([1, 2])
        node_tokens = torch.tensor([[10, 11, 20, 21]])
        # argmax(root)=55 matches no level-0 node token.
        argmax_rows = torch.tensor([[55, 1, 2, 3, 4]])
        acc, path, emitted = tree_greedy_accept(
            argmax_rows, node_tokens, parents, shape
        )
        assert acc.tolist() == [0]
        assert path.tolist() == [[-1, -1]]
        assert emitted.tolist() == [[55, -1, -1]]

    def test_break_at_level1(self):
        shape = self._shape()
        parents = _make_parents_22([1, 2])  # row 3 under row 1, row 4 under row 2
        node_tokens = torch.tensor([[10, 11, 20, 21]])
        # argmax(root)=11 -> accept row 2; argmax(row2)=77 but row 2's only
        # child (row 4) drafted 21 -> stop. Bonus = argmax(row 2) = 77.
        argmax_rows = torch.tensor([[11, 5, 77, 6, 7]])
        acc, path, emitted = tree_greedy_accept(
            argmax_rows, node_tokens, parents, shape
        )
        assert acc.tolist() == [1]
        assert path.tolist() == [[2, -1]]
        assert emitted.tolist() == [[11, 77, -1]]

    def test_batch_mixed(self):
        shape = self._shape()
        parents = torch.cat(
            [
                _make_parents_22([1, 1]),
                _make_parents_22([1, 2]),
                _make_parents_22([1, 2]),
            ],
            dim=0,
        )
        node_tokens = torch.tensor(
            [[10, 11, 20, 21], [10, 11, 20, 21], [10, 11, 20, 21]]
        )
        argmax_rows = torch.tensor(
            [
                [10, 21, 7, 8, 99],  # full path: rows 1, 4
                [55, 1, 2, 3, 4],  # break at level 0
                [11, 5, 77, 6, 7],  # break at level 1 (row 2)
            ]
        )
        acc, path, emitted = tree_greedy_accept(
            argmax_rows, node_tokens, parents, shape
        )
        assert acc.tolist() == [2, 0, 1]
        assert path.tolist() == [[1, 4], [-1, -1], [2, -1]]
        assert emitted.tolist() == [[10, 21, 99], [55, -1, -1], [11, 77, -1]]
        assert acc.dtype == torch.int32
        assert path.dtype == torch.int32
        assert emitted.dtype == torch.int64


def _old_predicate(
    *,
    enabled,
    max_seqlen_q,
    num_query_tokens,
    softmax_segm_rows,
    sliding_window_val=0,
    chunk_lookback=-1,
    use_causal=True,
    use_per_seq_causal=False,
    use_mm_prefix=False,
    is_batch_invariant=False,
):
    """Verbatim copy of can_use_small_q_3d_verifier before max_q_cap."""
    return (
        enabled
        and 1 < max_seqlen_q <= 8
        and sliding_window_val <= 0
        and chunk_lookback == -1
        and use_causal
        and not use_per_seq_causal
        and not use_mm_prefix
        and not is_batch_invariant
        and softmax_segm_rows is not None
        and num_query_tokens <= softmax_segm_rows
    )


class TestDefaultOffInvariance:
    @pytest.mark.parametrize("q", range(2, 13))
    @pytest.mark.parametrize("rows", [None, 8, 600])
    @pytest.mark.parametrize("enabled", [False, True])
    def test_matches_old_predicate_with_default_cap(self, q, rows, enabled):
        kwargs = dict(
            enabled=enabled,
            max_seqlen_q=q,
            num_query_tokens=q,
            softmax_segm_rows=rows,
        )
        assert can_use_small_q_3d_verifier(**kwargs) == _old_predicate(**kwargs)
