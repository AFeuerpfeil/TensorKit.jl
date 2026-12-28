# -----------------------------------------------------------------------------
# CUDA / GPUArrays internal-layout compatibility shim
# -----------------------------------------------------------------------------
# Centralizes all private `CuArray`, `DataRef`, `CuRefValue`, and `CUDACore`
# accesses needed by TensorKitCUDAExt so version drift fails loudly in one
# place instead of scattering raw field reads across files.
#
# Tested against CUDA 6.4.2–6.6.0 (GPUArrays 11.5–12.5).
#
# Summary of what cannot be expressed via public CUDA/GPUArrays API alone:
#   - `_cu_offset(x)`, `_cu_maxsize(x)`: byte offset and backing capacity
#     needed to distinguish an owned full-span `CuArray` from a derived view
#     (`view(M, :, 1)`, `vec`, `reshape`, `BufferAllocator` slices).
#   - `_cu_refcell(x)`, `_cu_refcount(x)`: `DataRef.rc.count[]` for sole-owner
#     checks before eager `CUDA.unsafe_free!`.
#   - `_cu_is_freed(x)`: `DataRef.freed` guard before inspecting or freeing.
#   - `_cu_raw_ptr(x)`: non-owning `CuPtr` without triggering
#     `CUDACore.take_ownership!` (crucial for CUDA stream capture).
#   - `_cu_ctx_isvalid(ctx)`, `_cu_stream_isvalid(st)`: `CUDA.CUDACore.isvalid`
#     (not exported on `CUDA` as a standalone binding; `Base.isvalid` is not
#     extended for `CuContext`/`CuStream` in CUDACore 6.4–6.6).
#   - `_cu_drain_retired!()`: `CUDACore.drain_retired` (added in CUDACore 6.5).
#   - `_CuRefValue`, `_CUcontext`, `_CUstream`: non-exported CUDACore types.

const _CuRefValue = CUDA.CUDACore.CuRefValue
const _CUcontext = CUDA.CUDACore.CUcontext
const _CUstream = CUDA.CUDACore.CUstream

function _check_cuda_layout_error(msg::AbstractString)
    throw(
        ErrorException(
            "TensorKitCUDAExt: incompatible CUDA/GPUArrays internal layout ($msg). " *
                "Installed CUDA=$(Base.pkgversion(CUDA)). Update ext/TensorKitCUDAExt/cuda_compat.jl."
        )
    )
end

@inline function _cu_storage(x::CuArray)
    hasfield(typeof(x), :data) || _check_cuda_layout_error("CuArray missing :data field")
    return getfield(x, :data)
end

@inline function _cu_offset(x::CuArray)::Int
    hasfield(typeof(x), :offset) || _check_cuda_layout_error("CuArray missing :offset field")
    return getfield(x, :offset)::Int
end

@inline function _cu_maxsize(x::CuArray)::Int
    hasfield(typeof(x), :maxsize) || _check_cuda_layout_error("CuArray missing :maxsize field")
    return getfield(x, :maxsize)::Int
end

@inline function _cu_is_freed(x::CuArray)::Bool
    d = _cu_storage(x)
    hasfield(typeof(d), :freed) || _check_cuda_layout_error("DataRef missing :freed field")
    return getfield(d, :freed)::Bool
end

@inline function _cu_refcell(x::CuArray)
    d = _cu_storage(x)
    hasfield(typeof(d), :rc) || _check_cuda_layout_error("DataRef missing :rc field")
    return getfield(d, :rc)
end

@inline function _cu_refcount(x::CuArray)::Int
    rc = _cu_refcell(x)
    hasfield(typeof(rc), :count) || _check_cuda_layout_error("RefCounted missing :count field")
    return getfield(rc, :count)[]::Int
end

@inline function _cu_is_owned_fullspan(x::CuArray)::Bool
    return !_cu_is_freed(x) &&
        sizeof(x) > 0 &&
        _cu_offset(x) == 0 &&
        sizeof(x) == _cu_maxsize(x) &&
        _cu_refcount(x) == 1
end

@inline function _cu_is_derived_view(x::CuArray)::Bool
    return !_cu_is_freed(x) &&
        sizeof(x) > 0 &&
        (_cu_offset(x) != 0 || sizeof(x) < _cu_maxsize(x) || _cu_refcount(x) > 1)
end

@inline function _cu_remaining_bytes(x::CuArray)::Int
    return _cu_maxsize(x) - _cu_offset(x)
end

# Non-owning raw device pointer (avoids `CUDACore.take_ownership!`).
@inline function _cu_raw_ptr(a::CuArray{T}) where {T}
    d = _cu_storage(a)
    m = d[]
    hasfield(typeof(m), :mem) || _check_cuda_layout_error("Managed missing :mem field")
    return convert(CuPtr{T}, getfield(m, :mem)) + _cu_offset(a)
end

@inline function _cu_raw_ptr(r::_CuRefValue{T}) where {T}
    hasfield(typeof(r), :buf) || _check_cuda_layout_error("CuRefValue missing :buf field")
    b = getfield(r, :buf)
    hasfield(typeof(b), :mem) || _check_cuda_layout_error("CuRefValue.buf missing :mem field")
    return convert(CuPtr{T}, getfield(b, :mem))
end

# Context / stream validity & retired-resource draining.
@inline function _cu_ctx_isvalid(ctx::CUDA.CuContext)::Bool
    cc = CUDA.CUDACore
    return isdefined(cc, :isvalid) ? cc.isvalid(ctx) : true
end

@inline function _cu_stream_isvalid(st::CUDA.CuStream)::Bool
    cc = CUDA.CUDACore
    return isdefined(cc, :isvalid) ? cc.isvalid(st) : true
end

@inline function _cu_stream_unique_id(st::CUDA.CuStream)::UInt64
    return isdefined(CUDA, :unique_id) ?
        UInt64(CUDA.unique_id(st)) :
        UInt64(Base.unsafe_convert(_CUstream, st))
end

@inline function _cu_drain_retired!()::Nothing
    if isdefined(CUDA.CUDACore, :drain_retired)
        CUDA.CUDACore.drain_retired()
    end
    return nothing
end

# Free a `CuRefValue` safely across CUDA versions:
# CUDA 6.6.0 does not define `CUDA.unsafe_free!(::CuRefValue)` and `CuRefValue` is
# managed by `resource_finalizer` (calling `CUDACore.release_now` eagerly would
# double-free when the finalizer runs). Only call `CUDA.unsafe_free!` when defined.
@inline function _cu_unsafe_free_ref!(r::_CuRefValue)::Nothing
    if hasmethod(CUDA.unsafe_free!, Tuple{typeof(r)})
        try
            CUDA.unsafe_free!(r)
        catch e
            e isa CUDA.CuError || rethrow()
        end
    end
    return nothing
end
