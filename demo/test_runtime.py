"""Device selection regression tests; no weights or CUDA hardware required."""
import unittest
from unittest.mock import patch
import torch
from demo.runtime import resolve_device, inference_dtype, inference_context


class DeviceTests(unittest.TestCase):
    def test_auto_prefers_cuda(self):
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(str(resolve_device()), "cuda:0")

    def test_no_cuda_falls_back(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(str(resolve_device()), "cpu")
            self.assertEqual(str(resolve_device("cuda:0")), "cpu")

    def test_explicit_cpu_even_with_cuda(self):
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(str(resolve_device("cpu")), "cpu")

    def test_requested_cuda_index(self):
        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=2):
            self.assertEqual(str(resolve_device("cuda:1")), "cuda:1")
            with self.assertRaises(ValueError):
                resolve_device("cuda:2")

    def test_cpu_avoids_mixed_precision(self):
        self.assertEqual(inference_dtype("cpu"), torch.float32)
        with inference_context("cpu", torch.float16):
            x = torch.ones(2, 2)
            self.assertEqual((x @ x).dtype, torch.float32)

    def test_cuda_precision_matches_hardware(self):
        with patch("torch.cuda.get_device_capability", return_value=(8, 6)):
            self.assertEqual(inference_dtype("cuda:0"), torch.bfloat16)
        with patch("torch.cuda.get_device_capability", return_value=(7, 0)):
            self.assertEqual(inference_dtype("cuda:0"), torch.float16)


if __name__ == "__main__":
    unittest.main()
