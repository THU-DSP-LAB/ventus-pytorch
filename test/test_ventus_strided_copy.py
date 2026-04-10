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
class TestVentusStridedCopy(unittest.TestCase):
    def test_copy_bool_to_float32_contiguous(self) -> None:
        cpu_src = (torch.arange(20) % 3 == 0).reshape(4, 5)
        ventus_src = cpu_src.to("ventus")
        ventus_dst = torch.empty(cpu_src.shape, dtype=torch.float32, device="ventus")

        ventus_dst.copy_(ventus_src)
        actual = ventus_dst.cpu()

        assert_close(actual, cpu_src.to(torch.float32), atol=0.0, rtol=0.0)

    def test_copy_int64_to_float32_contiguous(self) -> None:
        cpu_src = torch.arange(20, dtype=torch.int64).reshape(4, 5) - 7
        ventus_src = cpu_src.to("ventus")
        ventus_dst = torch.empty(cpu_src.shape, dtype=torch.float32, device="ventus")

        ventus_dst.copy_(ventus_src)
        actual = ventus_dst.cpu()

        assert_close(actual, cpu_src.to(torch.float32), atol=0.0, rtol=0.0)

    def test_copy_float32_to_bool_contiguous(self) -> None:
        cpu_src = torch.tensor(
            [[0.0, 1.0, -2.5, 0.0, 3.0], [4.0, 0.0, 0.0, -1.0, 2.0]],
            dtype=torch.float32,
        )
        ventus_src = cpu_src.to("ventus")
        ventus_dst = torch.empty(cpu_src.shape, dtype=torch.bool, device="ventus")

        ventus_dst.copy_(ventus_src)
        actual = ventus_dst.cpu()

        self.assertTrue(torch.equal(actual, cpu_src.to(torch.bool)))

    def test_contiguous_f32_view(self) -> None:
        base = torch.randn(5, 7, dtype=torch.float32)
        cpu_view = base[1:5, 1:6]
        ventus_view = base.to("ventus")[1:5, 1:6]

        actual = ventus_view.contiguous().cpu()
        assert_close(actual, cpu_view.contiguous(), atol=1e-5, rtol=1e-5)

    def test_contiguous_i64_view(self) -> None:
        base = torch.arange(48, dtype=torch.int64).reshape(6, 8)
        cpu_view = base[:, 1:7:2]
        ventus_view = base.to("ventus")[:, 1:7:2]

        actual = ventus_view.contiguous().cpu()
        self.assertTrue(torch.equal(actual, cpu_view.contiguous()))

    def test_copy_from_strided_bf16_source(self) -> None:
        base = torch.randn(6, 7, dtype=torch.bfloat16)
        cpu_src = base[:, 1:6]
        ventus_src = base.to("ventus")[:, 1:6]
        ventus_dst = torch.empty_like(ventus_src.contiguous())

        ventus_dst.copy_(ventus_src)
        actual = ventus_dst.cpu()

        assert_close(actual, cpu_src.contiguous(), atol=3e-2, rtol=3e-2)

    def test_copy_into_strided_bool_destination(self) -> None:
        src = (torch.arange(12) % 3 == 0).reshape(3, 4)
        dst_base = torch.zeros(5, 6, dtype=torch.bool)
        cpu_dst = dst_base.clone()
        cpu_dst[1:4, 1:5].copy_(src)

        ventus_src = src.to("ventus")
        ventus_dst_base = dst_base.to("ventus")
        ventus_dst_view = ventus_dst_base[1:4, 1:5]
        ventus_dst_view.copy_(ventus_src)

        actual = ventus_dst_base.cpu()
        self.assertTrue(torch.equal(actual, cpu_dst))

    def test_copy_from_transposed_f16_source(self) -> None:
        base = torch.randn(7, 5, dtype=torch.float16)
        cpu_src = base.t()
        ventus_src = base.to("ventus").t()
        ventus_dst = torch.empty_like(ventus_src.contiguous())

        ventus_dst.copy_(ventus_src)
        actual = ventus_dst.cpu()

        assert_close(actual, cpu_src.contiguous(), atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
