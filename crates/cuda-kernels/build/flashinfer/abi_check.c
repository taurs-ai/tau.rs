// Build-only check of the installed DLPack/TVM ABI used by launch.rs.
#include <stddef.h>
#include <tvm/ffi/c_api.h>

_Static_assert(kDLCUDA == 2, "CUDA device type differs");
_Static_assert(kDLInt == 0 && kDLUInt == 1 && kDLFloat == 2 && kDLBfloat == 4,
               "tensor dtype codes differ");
_Static_assert(sizeof(DLDataType) == 4, "DLDataType size differs");
_Static_assert(sizeof(DLTensor) == 48 && _Alignof(DLTensor) == 8,
               "DLTensor layout differs");
_Static_assert(offsetof(DLTensor, device) == 8 && sizeof(DLDevice) == 8,
               "DLTensor device layout differs");
_Static_assert(offsetof(DLTensor, ndim) == 16 && offsetof(DLTensor, dtype) == 20,
               "DLTensor ndim or dtype layout differs");
_Static_assert(offsetof(DLTensor, shape) == 24 && offsetof(DLTensor, strides) == 32,
               "DLTensor shape or stride layout differs");
_Static_assert(offsetof(DLTensor, byte_offset) == 40, "DLTensor offset layout differs");
_Static_assert(sizeof(TVMFFIAny) == 16 && _Alignof(TVMFFIAny) == 8,
               "TVMFFIAny layout differs");
_Static_assert(offsetof(TVMFFIAny, v_ptr) == 8, "TVMFFIAny value layout differs");
_Static_assert(kTVMFFINone == 0 && kTVMFFIInt == 1 && kTVMFFIFloat == 3
                   && kTVMFFIOpaquePtr == 4 && kTVMFFIDLTensorPtr == 7,
               "TVMFFIAny index codes differ");
