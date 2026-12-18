# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the V4.1 v41draft CUDA extension (SM70) into ./build/v41draft.so.

VLLM_V41_DRAFT_GEMV2 loads it from VLLM_V41_DRAFT_GEMV_LIB, defaulting to
benchmarks/deepseek_v41/v41draft/build/v41draft.so beside VLLM_V41K_LIB's v41k
directory. V41DRAFT_BUILD_DIR overrides the build directory.
"""

import os

from torch.utils import cpp_extension as ce

here = os.path.dirname(os.path.abspath(__file__))
build = os.environ.get("V41DRAFT_BUILD_DIR") or os.path.join(here, "build")
os.makedirs(build, exist_ok=True)
ce.load(
    name="v41draft",
    sources=[os.path.join(here, "v41draft.cu")],
    extra_cuda_cflags=[
        "-O3",
        "-gencode",
        "arch=compute_70,code=sm_70",
        "--expt-relaxed-constexpr",
        "-std=c++20",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    ],
    extra_cflags=["-O3", "-std=c++20"],
    is_python_module=False,
    build_directory=build,
    verbose=False,
)
print("built", os.path.join(build, "v41draft.so"))
