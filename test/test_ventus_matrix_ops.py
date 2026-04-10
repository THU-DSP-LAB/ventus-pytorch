import unittest

import torch
from torch.testing import assert_close


def has_ventus() -> bool:
    try:
        torch.empty(1, device="ventus")
        return True
    except Exception:
        return False


@unittest.skipUnless(has_ventus(), "Ventus backend is not available")
class TestVentusMatrixOps(unittest.TestCase):
    def test_mm_tf32_supports_transposed_rhs_view(self) -> None:
        lhs_base = torch.randn(8, 9, dtype=torch.float32)
        rhs_base = torch.randn(11, 7, dtype=torch.float32)

        lhs_cpu = lhs_base[1:6, 1:8]
        rhs_cpu = rhs_base.t()
        expected = torch.mm(lhs_cpu, rhs_cpu)

        lhs_ventus = lhs_base.to("ventus")[1:6, 1:8]
        rhs_ventus = rhs_base.to("ventus").t()
        actual = torch.mm(lhs_ventus, rhs_ventus).cpu()

        assert_close(actual, expected, atol=1e-2, rtol=1e-2)

    def test_addmm_fp16_supports_bias_and_strided_views(self) -> None:
        bias = torch.randn(11, dtype=torch.float16)
        lhs_base = torch.randn(7, 9, dtype=torch.float16)
        rhs_base = torch.randn(11, 7, dtype=torch.float16)

        lhs_cpu = lhs_base[1:6, 1:8]
        rhs_cpu = rhs_base.t()
        expected = torch.addmm(
            bias.float(),
            lhs_cpu.float(),
            rhs_cpu.float(),
        ).to(torch.float16)

        bias_ventus = bias.to("ventus")
        lhs_ventus = lhs_base.to("ventus")[1:6, 1:8]
        rhs_ventus = rhs_base.to("ventus").t()
        actual = torch.addmm(
            bias_ventus,
            lhs_ventus,
            rhs_ventus,
        ).cpu()

        assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    def test_bmm_bf16_supports_batched_views(self) -> None:
        lhs_base = torch.randn(2, 6, 7, dtype=torch.bfloat16)
        rhs_base = torch.randn(2, 5, 7, dtype=torch.bfloat16)

        lhs_cpu = lhs_base[:, 1:5, 2:6]
        rhs_cpu = rhs_base[:, 1:5, 2:6]
        expected = torch.bmm(
            lhs_cpu.float(),
            rhs_cpu.float(),
        ).to(torch.bfloat16)

        lhs_ventus = lhs_base.to("ventus")[:, 1:5, 2:6]
        rhs_ventus = rhs_base.to("ventus")[:, 1:5, 2:6]
        actual = torch.bmm(lhs_ventus, rhs_ventus).cpu()

        assert_close(actual, expected, atol=3e-2, rtol=3e-2)


if __name__ == "__main__":
    unittest.main()
