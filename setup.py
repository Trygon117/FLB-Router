import torch
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension, CUDA_HOME

use_cuda = (torch.version.cuda is not None) and (CUDA_HOME is not None)
ext_class = CUDAExtension if use_cuda else CppExtension
cxx_flags = ["-O3", "-std=c++20"]
if use_cuda:
    cxx_flags.append("-DWITH_CUDA")

setup(
    name="FLB-Router",
    version="0.1.0",
    author="Abraham Furlan",
    description="C++ and CUDA Wavefront Routing Engine for FLB Architectures",
    package_dir={"": "src"},
    packages=find_packages(where="src", exclude=["tests", "tests.*", "benchmarks", "benchmarks.*"]),
    ext_modules=[
        ext_class(
            name="flb_router._C",
            sources = [
                "src/backend/bindings.cpp",
                "src/backend/convergence.cpp",
                "src/backend/router.cpp",
                "src/backend/stream_manager.cpp",
            ],
            include_dirs=["src/backend"],
            extra_compile_args={
                "cxx": cxx_flags
            },
        )
    ],
    cmdclass={
        "build_ext": BuildExtension
    },
)