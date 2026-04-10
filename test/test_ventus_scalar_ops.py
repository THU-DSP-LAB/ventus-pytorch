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
class TestVentusScalarOps(unittest.TestCase):
    def test_bool_float_cast(self) -> None:
        cpu = (torch.arange(12) % 2 == 0).reshape(3, 4)
        ventus = cpu.to("ventus")

        actual = ventus.float().cpu()
        expected = cpu.float()

        assert_close(actual, expected, atol=0.0, rtol=0.0)

    def test_int64_float_cast(self) -> None:
        cpu = (torch.arange(12, dtype=torch.int64) - 5).reshape(3, 4)
        ventus = cpu.to("ventus")

        actual = ventus.float().cpu()
        expected = cpu.float()

        assert_close(actual, expected, atol=0.0, rtol=0.0)

    def test_float_bool_cast(self) -> None:
        cpu = torch.tensor(
            [[0.0, 1.0, -2.0, 0.0], [3.5, 0.0, 0.25, -4.0]],
            dtype=torch.float32,
        )
        ventus = cpu.to("ventus")

        actual = ventus.bool().cpu()
        expected = cpu.bool()

        self.assertTrue(torch.equal(actual, expected))

    def test_mul_scalar_float(self) -> None:
        cpu = torch.randn(4, 5, dtype=torch.float32)
        ventus = cpu.to("ventus")
        actual = (ventus * 0.5).cpu()
        expected = cpu * 0.5
        assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_add_scalar_fp16(self) -> None:
        cpu = torch.randn(4, 5, dtype=torch.float16)
        ventus = cpu.to("ventus")
        actual = (ventus + 1.25).cpu()
        expected = cpu + 1.25
        assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    def test_div_scalar_bf16(self) -> None:
        cpu = torch.randn(4, 5, dtype=torch.bfloat16)
        ventus = cpu.to("ventus")
        actual = (ventus / 2.0).cpu()
        expected = cpu / 2.0
        assert_close(actual, expected, atol=3e-2, rtol=3e-2)

    def test_where_scalar_self(self) -> None:
        cond = (torch.arange(12).reshape(3, 4) % 2 == 0)
        other = torch.randn(3, 4, dtype=torch.float32)
        expected = torch.where(cond, 0.0, other)
        actual = torch.where(cond.to("ventus"), 0.0, other.to("ventus")).cpu()
        assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_where_scalar_other(self) -> None:
        cond = (torch.arange(12).reshape(3, 4) % 2 == 0)
        self_tensor = torch.randn(3, 4, dtype=torch.float32)
        expected = torch.where(cond, self_tensor, float("-inf"))
        actual = torch.where(
            cond.to("ventus"),
            self_tensor.to("ventus"),
            float("-inf"),
        ).cpu()
        assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_sdpa_smoke(self) -> None:
        q = torch.randn(1, 2, 5, 8, dtype=torch.float32)
        k = torch.randn(1, 2, 5, 8, dtype=torch.float32)
        v = torch.randn(1, 2, 5, 8, dtype=torch.float32)

        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        actual = torch.nn.functional.scaled_dot_product_attention(
            q.to("ventus"),
            k.to("ventus"),
            v.to("ventus"),
        ).cpu()

        assert_close(actual, expected, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
