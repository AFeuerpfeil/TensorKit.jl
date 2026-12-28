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
"""
    reclaim_gpu_gemm_caches!(; include_pinned::Bool = false) -> Nothing

Reclaim unpinned (or all, when `include_pinned = true`) entries from the CUDA grouped-GEMM
plan, pointer-scratch, and scalar-reference caches. No-op when `TensorKitCUDAExt` is not loaded.
"""
function reclaim_gpu_gemm_caches!(; include_pinned::Bool = false)::Nothing
    ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    isnothing(ext) || Base.invokelatest(() -> ext._reclaim_gemm_cache!(include_pinned))
    return nothing
end
const _reclaim_gpu_gemm_caches! = reclaim_gpu_gemm_caches!

"""
    gemm_cache_bytes() -> Int

Return the tracked GPU byte size of CUDA grouped-GEMM caches (plans, pointer scratch,
scalar refs, graph-pinned refs, and deferred victims), or `0` when `TensorKitCUDAExt` is
not loaded. See also [`cache_bytes`](@ref).
"""
function gemm_cache_bytes()::Int
    ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    return isnothing(ext) ? 0 : Base.invokelatest(() -> ext._gemm_cache_bytes())::Int
end
const _gpu_gemm_cache_bytes = gemm_cache_bytes

"""
    unpin_gpu_gemm_stream!(stream) -> Nothing
    unpin_gpu_gemm_stream!(sid, stream) -> Nothing

Unpin CUDA grouped-GEMM cache entries associated with `stream` (or stream id `sid`) after
the corresponding instantiated `CuGraphExec` has been finalized. No-op when
`TensorKitCUDAExt` is not loaded.
"""
function unpin_gpu_gemm_stream!(stream)::Nothing
    ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    isnothing(ext) || Base.invokelatest(() -> ext._unpin_gpu_gemm_stream_ext!(stream))
    return nothing
end
function unpin_gpu_gemm_stream!(sid, stream)::Nothing
    ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    isnothing(ext) || Base.invokelatest(() -> ext._unpin_gpu_gemm_stream_ext!(sid, stream))
    return nothing
end
const _unpin_gpu_gemm_stream! = unpin_gpu_gemm_stream!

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

# Default per-cache byte cap for device tree-transformer caches (512 MiB each).
# Read by `MemoizationKit.default_cache_settings` when a device cache is first created;
# use [`set_device_cache_bytes!`](@ref) to update both the default for future caches and
# all already-instantiated device tree-transformer caches.
const DEFAULT_DEVICE_TREE_CACHE_BYTES = 512 * 1024 * 1024
const DEVICE_TREE_CACHE_MAX_BYTES = Ref{Int}(DEFAULT_DEVICE_TREE_CACHE_BYTES)

"""
    set_device_cache_bytes!(n::Integer)::Int

Set the per-cache byte limit for GPU device tree-transformer caches (`device_treebraider`,
`device_treetransposer`, `device_treetracer`, `device_treetwister`) to `n` bytes (`n >= 0`).
Updates `DEVICE_TREE_CACHE_MAX_BYTES[]` for newly created caches and resizes all existing
device tree-transformer `MemoizationKit` caches via `MemoizationKit.set_cache_size!`
(evicting entries immediately if needed). Returns `Int(n)`.

See also [`cache_bytes`](@ref) and [`empty_caches!`](@ref).
"""
function set_device_cache_bytes!(n::Integer)::Int
    nb = Int(n)
    nb >= 0 || throw(ArgumentError("`n` must be non-negative, got $nb"))
    DEVICE_TREE_CACHE_MAX_BYTES[] = nb
    for f in _DEVICE_TREE_CACHE_FUNCTIONS
        MemoizationKit.set_cache_size!(f, nb; by = MemoizationKit.cachesize)
    end
    return nb
end

function _memoization_cache_bytes(cache)::Int
    stats = MemoizationKit.cache_stats(cache)
    if stats.by === MemoizationKit.cachesize
        return Int(stats.currentsize)
    end
    total = 0
    for val in values(cache)
        total += Int(MemoizationKit.cachesize(val))
    end
    return total
end

"""
    empty_caches!(; weights_only::Bool = false, device_only::Bool = false)::Nothing

Public (unexported) hook to clear TensorKit's global caches.

When both flags are `false` (default), clears all TensorKit global caches via
[`empty_globalcaches!`](@ref). When `weights_only = true`, clears only the
`TensorKitKrylovKitExt` non-Abelian inner-product weights cache, leaving `MemoizationKit`
structure and tree-transformer caches intact. When `device_only = true`, clears only the
GPU device tree-transformer caches (`device_treebraider`, `device_treetransposer`,
`device_treetracer`, `device_treetwister`), leaving host caches, the weights cache, and
CUDA grouped-GEMM caches intact. Passing both `weights_only = true` and `device_only = true`
throws an `ArgumentError`. Thread-safe and safe to call mid-run; cleared entries are
recomputed lazily on demand.

See also [`empty_globalcaches!`](@ref) and [`cache_bytes`](@ref).
"""
function empty_caches!(; weights_only::Bool = false, device_only::Bool = false)::Nothing
    weights_only && device_only &&
        throw(ArgumentError("`weights_only` and `device_only` cannot both be true"))
    if weights_only
        _empty_weights_cache!()
    elseif device_only
        for f in _DEVICE_TREE_CACHE_FUNCTIONS
            MemoizationKit.empty_caches!(f)
        end
    else
        empty_globalcaches!()
    end
    return nothing
end

"""
    cache_bytes(; weights_only::Bool = false, device_only::Bool = false, gemm::Bool = !device_only)::Int

Return the tracked size in bytes of TensorKit's global caches.

When `weights_only = true`, returns only the tracked byte size of the `TensorKitKrylovKitExt`
non-Abelian inner-product weights cache in O(1) time (or `0` when the extension is not loaded).
When `device_only = true`, returns the tracked byte size of the GPU device tree-transformer
caches (`device_treebraider`, `device_treetransposer`, `device_treetracer`,
`device_treetwister`; `0` when empty or when no GPU extension has populated them), plus
grouped-GEMM device buffers when `gemm = true` (defaults to `false` when `device_only = true`
to match `empty_caches!(; device_only = true)`).
When both flags are `false` (default), sums the weights cache, all `MemoizationKit`
cached-value sizes owned by `TensorKit` (using `cache_stats(c).currentsize` when
byte-measured, otherwise summing `MemoizationKit.cachesize` over a thread-safe snapshot of
values), and — when `gemm = true` (default) — CUDA grouped-GEMM device buffers (plans,
pointer scratch, scalar refs, graph-pinned refs, and deferred victims).
Passing both `weights_only = true` and `device_only = true` throws an `ArgumentError`.

See also [`empty_caches!`](@ref), [`empty_globalcaches!`](@ref), and [`set_device_cache_bytes!`](@ref).
"""
function cache_bytes(; weights_only::Bool = false, device_only::Bool = false, gemm::Bool = !device_only)::Int
    weights_only && device_only &&
        throw(ArgumentError("`weights_only` and `device_only` cannot both be true"))
    weights_only && return _weights_cache_bytes()
    if device_only
        total = gemm ? _gpu_gemm_cache_bytes() : 0
        for f in _DEVICE_TREE_CACHE_FUNCTIONS
            for (_, cache) in MemoizationKit.cache_info(f)
                total += _memoization_cache_bytes(cache)
            end
        end
        return total
    end
    total = _weights_cache_bytes() + (gemm ? _gpu_gemm_cache_bytes() : 0)
    for (_, cache) in MemoizationKit.cache_info(TensorKit)
        total += _memoization_cache_bytes(cache)
    end
    return total
end

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Meta.parse("public empty_caches!, cache_bytes, set_device_cache_bytes!, DEVICE_TREE_CACHE_MAX_BYTES"))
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
