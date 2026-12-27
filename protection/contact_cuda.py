"""Small NVRTC/driver wrapper for an in-memory conservative contact filter."""

import ctypes as C
import sys
from pathlib import Path

import numpy as np
import torch

import sheet_reduce as sr

P = C.c_void_p
I = C.c_int


def check(rc):
    if rc:
        raise RuntimeError("CUDA code", rc)


def load():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Protected export needs CUDA-enabled PyTorch and an NVIDIA GPU."
        )
    torch.cuda.init()
    _context_owner = torch.zeros(1, device="cuda")
    major, minor = torch.cuda.get_device_capability()
    cuda = C.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    if sys.platform == "win32":
        filename = next(
            (Path(torch.__file__).parent / "lib").glob("nvrtc64_*_0.dll"), None
        )
        if filename is None:
            raise RuntimeError(
                "NVRTC missing in torch/lib. Install a CUDA build of PyTorch."
            )
        nv = C.CDLL(str(filename))
    else:
        nv = C.CDLL("libnvrtc.so.12")
    src = Path(__file__).with_name("contact_filter.cu").read_bytes()
    program = P()
    check(
        nv.nvrtcCreateProgram(
            C.byref(program), src, b"contact_filter.cu", 0, None, None
        )
    )
    args = [
        b"--std=c++14",
        b"--fmad=false",
        f"--gpu-architecture=compute_{major}{minor}".encode(),
    ]
    rc = nv.nvrtcCompileProgram(program, len(args), (C.c_char_p * len(args))(*args))
    size = C.c_size_t()
    check(nv.nvrtcGetProgramLogSize(program, C.byref(size)))
    log = C.create_string_buffer(size.value)
    check(nv.nvrtcGetProgramLog(program, log))
    if rc:
        raise RuntimeError(log.value)
    check(nv.nvrtcGetPTXSize(program, C.byref(size)))
    ptx = C.create_string_buffer(size.value)
    check(nv.nvrtcGetPTX(program, ptx))
    check(nv.nvrtcDestroyProgram(C.byref(program)))
    module = P()
    check(cuda.cuModuleLoadData(C.byref(module), ptx))
    fun = P()
    check(cuda.cuModuleGetFunction(C.byref(fun), module, b"detect"))
    return cuda, module, fun


def device(a):
    return torch.as_tensor(np.ascontiguousarray(a), device="cuda")


class Filter:
    def __init__(self, resources, m):
        self.resources = resources
        assert (
            m.ndim == 3 and m.shape[2] == 3 and m.dtype == np.float32 and m.size < 2**31
        )
        self.width = m.shape[1]
        self.cols = self.width // 2
        self.inputs = [device(m), device(sr.TRI.astype("i4")), device(sr.COUNT)]

    def __call__(self, z, pairs):
        cuda, _, fun = self.resources
        n = len(pairs)
        if not n:
            return np.empty(0, "i4")
        assert z.dtype == torch.uint8 and z.is_cuda and z.is_contiguous()
        assert (
            pairs.dtype == torch.int32
            and pairs.is_cuda
            and pairs.shape == (n, 2)
            and pairs.is_contiguous()
        )
        out = torch.empty(n, device="cuda", dtype=torch.int32)
        params = [P(x.data_ptr()) for x in [*self.inputs, z, pairs, out]] + [
            I(n),
            I(self.cols),
            I(self.width),
        ]
        addresses = (P * len(params))(*(C.addressof(v) for v in params))
        stream = P(torch.cuda.current_stream().cuda_stream)
        check(
            cuda.cuLaunchKernel(
                fun, (n + 127) // 128, 1, 1, 128, 1, 1, 0, stream, addresses, None
            )
        )
        return out.cpu().numpy()
