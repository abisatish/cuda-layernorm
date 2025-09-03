from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="cuda_layernorm",
    ext_modules=[
        CUDAExtension(
            name="cuda_layernorm",
            sources=[
                "ops/layernorm.cpp",
                "ops/layernorm_cuda.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--use_fast_math"]
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
)