# Internal CUDA grouped-GEMM & device-cache adapter API
# -----------------------------------------------------------------------------
# Generic functions with CPU fallbacks in `TensorKit` core, specialized for CUDA
# types in `TensorKitCUDAExt`. Downstream extensions (such as `MPSKitCUDAExt`)
# target these adapter entrypoints rather than reaching into private symbols of
# `TensorKitCUDAExt`.

"""
    GemmBlockDesc

Host-side descriptor for a single block GEMM `C += α * op(A) * op(B)` using
zero-based element offsets (`offA`, `offB`, `offC`) into flat tensor storage.
"""
struct GemmBlockDesc
    offA::Int64
    offB::Int64
    offC::Int64
    m::Int32
    n::Int32
    k::Int32
    lda::Int32
    ldb::Int32
    ldc::Int32
end

"""
    AbstractGemmPlan

Abstract supertype for compiled GPU grouped-GEMM execution plans managed by
`TensorKitCUDAExt`.
"""
abstract type AbstractGemmPlan end

"""
    GemmSupportedEltype

Element types natively supported by the grouped-GEMM CUDA kernels and cuBLAS dispatch.
"""
const GemmSupportedEltype = Union{Float32, ComplexF32, Float64, ComplexF64}

@inline function _cuda_ext_call(fn::Symbol, default)
    ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    return isnothing(ext) ? default : Base.invokelatest(getfield(ext, fn))
end

"""
    cuda_ctx()

Return the active `CUDA.CuContext` when `TensorKitCUDAExt` is loaded, or `nothing` on CPU.
"""
cuda_ctx() = _cuda_ext_call(:_cuda_ctx, nothing)

"""
    gemm_ctx_id(ctx) -> UInt

Return an opaque integer identifier for CUDA context `ctx` (cached in task-local storage),
or `UInt(0)` on CPU / non-CUDA contexts.
"""
@inline gemm_ctx_id(::Any)::UInt = UInt(0)

"""
    cuda_ctx_id() -> UInt

Return [`gemm_ctx_id`](@ref) for the current CUDA context, or `UInt(0)` on CPU.
"""
cuda_ctx_id()::UInt = _cuda_ext_call(:_cuda_ctx_id, UInt(0))::UInt

"""
    cuda_ctx_isvalid(ctx) -> Bool

Return `true` when `ctx` is a valid live CUDA context; `false` on CPU / non-CUDA inputs.
"""
@inline cuda_ctx_isvalid(::Any)::Bool = false

"""
    gemm_stream_id(st) -> UInt64

Return a unique non-reused identifier for stream `st` (cached in TLS / stream table),
or `UInt64(0)` on CPU / invalid / capturing streams.
"""
@inline gemm_stream_id(::Any)::UInt64 = UInt64(0)

"""
    cuda_stream_id() -> UInt

Return `UInt(gemm_stream_id(current_stream))`, or `UInt(0)` on CPU.
"""
cuda_stream_id()::UInt = _cuda_ext_call(:_cuda_stream_id, UInt(0))::UInt

"""
    is_gemm_capturing([st]) -> Bool

Return `true` when stream `st` (or the current CUDA stream) is actively recording a CUDA
graph; `false` on CPU.
"""
@inline is_gemm_capturing(::Any)::Bool = false
is_gemm_capturing()::Bool = _cuda_ext_call(:_is_gemm_capturing, false)::Bool

"""
    gemm_device_id(data) -> Int

Return the integer GPU device ordinal owning `data`, or `-1` on CPU arrays.
"""
@inline gemm_device_id(::Any)::Int = -1

"""
    with_gemm_dev(f, dev_or_data)

Execute `f()` on the GPU device associated with `dev_or_data` (either a `CuDevice` or a
`CuArray`), or directly on CPU.
"""
@inline with_gemm_dev(f, ::Any) = f()

"""
    with_valid_ctx(f, ctx)

Execute `f()` inside CUDA context `ctx` if `ctx` is valid, returning `nothing` otherwise
(and on CPU).
"""
@inline with_valid_ctx(f, ::Any) = nothing

"""
    collect_valid_ctxs!(ctxs, entries) -> Nothing

Append distinct valid `CuContext`s from `entries` (each having `.ctx`) into `ctxs`.
No-op on CPU.
"""
@inline collect_valid_ctxs!(::AbstractVector, entries)::Nothing = nothing

"""
    sync_context!(ctx) -> Bool

Synchronize device work for CUDA context `ctx` if functional, valid, and not capturing.
Returns `true` on success, `false` otherwise (and on CPU).
"""
@inline sync_context!(::Any)::Bool = false

"""
    drain_retired_streams!() -> Nothing

Drain retired CUDA stream handles if `CUDA` is functional and not capturing. No-op on CPU.
"""
function drain_retired_streams!()::Nothing
    ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    isnothing(ext) || Base.invokelatest(ext._drain_retired_streams!)
    return nothing
end

"""
    is_stream_live(wr) -> Bool

Return `true` if `wr` is `nothing` (unscoped pin) or a `WeakRef` to a still-valid
`CUDA.CuStream`; `false` otherwise.
"""
@inline is_stream_live(::Nothing)::Bool = true
@inline is_stream_live(::Any)::Bool = false

"""
    is_stream_entry_live_other(entry_sid::UInt64, wr, sid::UInt64, stream = nothing) -> Bool

Return `true` if a pinned stream entry `(entry_sid, wr)` is still live AND refers to a
stream different from `(sid, stream)`.
"""
@inline function is_stream_entry_live_other(
        entry_sid::UInt64,
        wr,
        sid::UInt64,
        stream = nothing,
    )::Bool
    is_stream_live(wr) || return false
    (sid != UInt64(0) && entry_sid == sid) && return false
    (stream !== nothing && wr !== nothing && wr.value === stream) && return false
    return true
end

"""
    alloc_on_helper_stream(f, [ctx])

Execute `f()` on TensorKit's synchronized non-blocking helper allocation stream for `ctx`
so CUDA graph capture never records allocations on the capture stream. Runs `f()` directly on CPU.
"""
@inline alloc_on_helper_stream(f, ::Any) = f()
@inline alloc_on_helper_stream(f) = alloc_on_helper_stream(f, cuda_ctx())

"""
    gemm_scalar(::Type{T}, x)

Convert a scalar (including `TensorOperations.One` and `TensorOperations.Zero`) to type `T`.
"""
@inline gemm_scalar(::Type{T}, x::Number) where {T} = convert(T, x)
@inline gemm_scalar(::Type{T}, ::TO.One) where {T} = one(T)
@inline gemm_scalar(::Type{T}, ::TO.Zero) where {T} = zero(T)

"""
    ensure_gemm_scalars_seeded!(ctx, ::Type{T}) -> Nothing

Pre-seed common GEMM scalar constants (`0`, `1`, `-1`) on device for `(ctx, T)` outside
stream capture. No-op on CPU.
"""
@inline ensure_gemm_scalars_seeded!(::Any, ::Type{T}) where {T} = nothing

"""
    gemm_scalar_ref(ctx, ::Type{T}, val)

Return a device `CuRef{T}` holding `val` (cached per `(ctx, T, val)` with graph pinning),
or `Ref(convert(T, val))` on CPU.
"""
@inline gemm_scalar_ref(::Any, ::Type{T}, val) where {T} = Ref(convert(T, val))

"""
    raw_cu_ptr(x)

Return the raw `CuPtr` for a `CuArray` or `CuRefValue` without triggering `take_ownership!`.
Identity on non-CUDA objects.
"""
@inline raw_cu_ptr(x) = x

"""
    cu_buffers_overlap(a, b) -> Bool

Return `true` if device vectors `a` and `b` overlap in memory; `false` on CPU fallbacks.
"""
@inline cu_buffers_overlap(::Any, ::Any)::Bool = false

"""
    safe_unsafe_free!(v) -> Nothing

Safely call `CUDA.unsafe_free!(v)` swallowing `CuError`s, or no-op on `nothing` / CPU arrays.
"""
@inline safe_unsafe_free!(::Any)::Nothing = nothing

"""
    upload_uncached(::Type{A}, vec::AbstractVector)

Upload `vec` directly to an array of storage family `A` (e.g. `CuVector` or `Vector`)
without going through buffer pools.
"""
@inline upload_uncached(::Type{Vector}, vec::AbstractVector) = collect(vec)

"""
    raw_device_vec(a::AbstractVector)

Return an untracked device vector view (`CuDeviceVector` on CUDA) inside `GC.@preserve`
without triggering `CUDACore.take_ownership!`. Identity on CPU `AbstractVector`s.
"""
@inline raw_device_vec(a::AbstractVector) = a

"""
    get_ptr_scratch(ctx, nl::Int; lease::Bool = false)

Fetch (or allocate outside capture) per-`(ctx, stream)` batched GEMM pointer scratch
arrays of length at least `nl`. Throws on CPU without CUDA.
"""
function get_ptr_scratch(::Any, nl::Int; lease::Bool = false)
    throw(ErrorException("TensorKit: CUDA GEMM pointer scratch requires CUDA / TensorKitCUDAExt"))
end

"""
    release_ptr_scratch!(ps) -> Nothing

Release an in-flight lease acquired via `get_ptr_scratch(...; lease = true)`. No-op on CPU.
"""
@inline release_ptr_scratch!(::Any)::Nothing = nothing

"""
    lookup_gemm_plan(key, st, capturing::Bool = false, sid::UInt64 = UInt64(0); lease::Bool = false)

Look up a cached grouped-GEMM plan under `key`, pinning for `st` when `capturing == true`
and optionally acquiring an in-flight lease. Returns `nothing` on miss or CPU.
"""
@inline function lookup_gemm_plan(
        key, ::Any, capturing::Bool = false, sid::UInt64 = UInt64(0); lease::Bool = false
    )
    return nothing
end

"""
    cache_gemm_plan!(key, plan::AbstractGemmPlan; lease::Bool = false)

Insert `plan` into the shared grouped-GEMM cache under `key` (returning the canonical
cached plan), optionally acquiring an in-flight lease.
"""
@inline cache_gemm_plan!(key, plan::AbstractGemmPlan; lease::Bool = false) = plan

"""
    build_gemm_plan(descs, ctx) -> AbstractGemmPlan

Compile a grouped-GEMM execution plan for `descs::Vector{GemmBlockDesc}` on CUDA context
`ctx`. Throws on CPU without CUDA.
"""
function build_gemm_plan(descs, ::Any)
    throw(ErrorException("TensorKit: CUDA grouped-GEMM requires CUDA / TensorKitCUDAExt"))
end

"""
    execute_gemm_plan!(plan::AbstractGemmPlan, dataC, dataA, dataB, α, β, transA::Bool, transB::Bool)

Execute a compiled grouped-GEMM `plan` on flat device storage `dataC`, `dataA`, `dataB`.
Throws on CPU without CUDA.
"""
function execute_gemm_plan!(
        ::AbstractGemmPlan, dataC, dataA, dataB, α, β, transA::Bool, transB::Bool
    )
    throw(ErrorException("TensorKit: CUDA grouped-GEMM requires CUDA / TensorKitCUDAExt"))
end

"""
    release_gemm_plan!(plan::AbstractGemmPlan) -> Nothing

Release an in-flight lease on `plan`. No-op on CPU.
"""
@inline release_gemm_plan!(::AbstractGemmPlan)::Nothing = nothing

"""
    gemm_in_flight_count(entry) -> Int

Return the current atomic in-flight lease count for a GEMM plan or pointer-scratch entry,
or `0` on CPU / unknown entries.
"""
@inline gemm_in_flight_count(::Any)::Int = 0

"""
    free_gemm_plan!(plan::AbstractGemmPlan) -> Nothing

Free device metadata buffers owned by an uncached `plan`. No-op on CPU.
"""
@inline free_gemm_plan!(::AbstractGemmPlan)::Nothing = nothing

"""
    get_dense_mul_plan(bsA, bsB, bsC, adjA::Bool, adjB::Bool, ::Type{T}, ctx; lease::Bool = false)

Look up or compile & cache a dense block-multiplication GEMM plan for block structures
`(bsA, bsB, bsC)` and element type `T` on CUDA context `ctx`. Throws on CPU without CUDA.
"""
function get_dense_mul_plan(
        bsA, bsB, bsC, adjA::Bool, adjB::Bool, ::Type{T}, ::Any; lease::Bool = false
    ) where {T}
    throw(ErrorException("TensorKit: CUDA grouped-GEMM requires CUDA / TensorKitCUDAExt"))
end
