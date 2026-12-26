# Caching of the fusion tree manipulations and tensor structures is provided by MemoizationKit.jl.
# `CacheStyle` is imported (not just used) so that the `CacheStyle(::typeof(f), ...)`
# specializations in TensorKit, and those of users, extend `MemoizationKit.CacheStyle`.
import MemoizationKit: CacheStyle
using MemoizationKit: MemoizationKit, @cached, NoCache, GlobalCache, Hashed

# Buffer payloads can be measured without visiting their elements when stored inline.
# Reference-containing sector/scalar types need the recursive fallback to include their data.
_cache_payload_size(a::Array{T}) where {T} = isbitstype(T) ? sizeof(a) : Base.summarysize(a)

# Include the index tables as well as the values (Dictionaries 0.4's Indices layout).
function _cache_payload_size(inds::Indices)
    return sizeof(getfield(inds, :slots)) + sizeof(getfield(inds, :hashes)) +
        _cache_payload_size(getfield(inds, :values))
end

# Internal hooks for GPU grouped-GEMM cache lifecycle (delegated via `Base.get_extension`
# and `Base.invokelatest` to avoid method overwrites and Julia 1.12+ world-age / binding-
# partition issues when `TensorKitCUDAExt` is loaded after a caller's world age).
function _reclaim_gpu_gemm_caches!(; include_pinned::Bool = false)::Nothing
    ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    isnothing(ext) || Base.invokelatest(() -> ext._reclaim_gemm_cache!(include_pinned))
    return nothing
end
function _unpin_gpu_gemm_stream!(stream)::Nothing
    ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    isnothing(ext) || Base.invokelatest(() -> ext._unpin_gpu_gemm_stream_ext!(stream))
    return nothing
end
function _unpin_gpu_gemm_stream!(sid, stream)::Nothing
    ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    isnothing(ext) || Base.invokelatest(() -> ext._unpin_gpu_gemm_stream_ext!(sid, stream))
    return nothing
end

# Internal hooks for the KrylovKit non-Abelian inner-product weights cache lifecycle
# (same `Base.get_extension` + `Base.invokelatest` pattern as `_reclaim_gpu_gemm_caches!`).
function _empty_weights_cache!()::Nothing
    ext = Base.get_extension(TensorKit, :TensorKitKrylovKitExt)
    isnothing(ext) || Base.invokelatest(() -> ext._empty_weights_cache!())
    return nothing
end
function _weights_cache_bytes()::Int
    ext = Base.get_extension(TensorKit, :TensorKitKrylovKitExt)
    return isnothing(ext) ? 0 : Base.invokelatest(() -> ext._weights_cache_bytes())::Int
end

"""
    empty_globalcaches!()

Empty the global caches of TensorKit, including memoized index-manipulation and tensor-structure
caches (`MemoizationKit`), unpinned GPU grouped-GEMM caches (when `TensorKitCUDAExt` is loaded),
and the KrylovKit non-Abelian inner-product weights cache (when `TensorKitKrylovKitExt` is loaded).
These mostly contain bookkeeping for various different index manipulations and tensor structures,
so clearing this out can free up some memory whenever you have a workflow that involves a large variety of structures.
For example, you may want to clear the cache when working with different symmetries, or in algorithms that dynamically alter the sizes of tensors.
Since everything is recomputed on demand, this is purely a memory measure.

See also [`empty_caches!`](@ref), [`cache_bytes`](@ref), and [`global_cache_info`](@ref).
"""
function empty_globalcaches!()
    MemoizationKit.empty_caches!(TensorKit)
    _reclaim_gpu_gemm_caches!()
    _empty_weights_cache!()
    return nothing
end

"""
    empty_caches!(; weights_only::Bool = false)::Nothing

Public (unexported) hook to clear TensorKit's global caches.

When `weights_only = false` (default), clears all TensorKit global caches via
[`empty_globalcaches!`](@ref). When `weights_only = true`, clears only the
`TensorKitKrylovKitExt` non-Abelian inner-product weights cache, leaving `MemoizationKit`
structure and tree-transformer caches intact. Thread-safe and safe to call mid-run; cleared
entries are recomputed lazily on demand.

See also [`empty_globalcaches!`](@ref) and [`cache_bytes`](@ref).
"""
function empty_caches!(; weights_only::Bool = false)::Nothing
    if weights_only
        _empty_weights_cache!()
    else
        empty_globalcaches!()
    end
    return nothing
end

"""
    cache_bytes(; weights_only::Bool = false)::Int

Return the tracked size in bytes of TensorKit's global host caches.

When `weights_only = true`, returns only the tracked byte size of the `TensorKitKrylovKitExt`
non-Abelian inner-product weights cache in O(1) time (or `0` when the extension is not loaded).
When `weights_only = false` (default), adds the `MemoizationKit` cached-value sizes owned by
`TensorKit` (using `cache_stats(c).currentsize` when byte-measured, otherwise summing
`MemoizationKit.cachesize` over a thread-safe snapshot of values). Device-side CUDA
grouped-GEMM buffers are not included.

See also [`empty_caches!`](@ref) and [`empty_globalcaches!`](@ref).
"""
function cache_bytes(; weights_only::Bool = false)::Int
    total = _weights_cache_bytes()
    weights_only && return total
    for (_, cache) in MemoizationKit.cache_info(TensorKit)
        stats = MemoizationKit.cache_stats(cache)
        if stats.by === MemoizationKit.cachesize
            total += Int(stats.currentsize)
        else
            for val in values(cache)
                total += Int(MemoizationKit.cachesize(val))
            end
        end
    end
    return total
end

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Meta.parse("public empty_caches!, cache_bytes"))
end

"""
    global_cache_info([io::IO = stdout])

Print the hit/miss statistics and current size of every global cache of TensorKit.

See also [`empty_globalcaches!`](@ref).
"""
function global_cache_info(io::IO = stdout)
    for (f, cache) in MemoizationKit.cache_info(TensorKit)
        println(io, nameof(f), ":\t", cache)
    end
    return
end
