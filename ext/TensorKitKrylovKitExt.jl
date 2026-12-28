module TensorKitKrylovKitExt

using TensorKit
using TensorKit: TensorMap, AdjointTensorMap, IndexSpace, HomSpace, InnerProductStyle,
    EuclideanInnerProduct, FusionStyle, UniqueFusion, sectortype, space, blockstructure, dim
using KrylovKit: KrylovKit

# ==============================================================================
# Thread-safe bounded LRU host cache for non-Abelian inner-product weights
# ==============================================================================

mutable struct _WeightsCacheNode
    key::Tuple{Any, DataType}
    val::Any
    bytes::Int
    prev::Union{Nothing, _WeightsCacheNode}
    next::Union{Nothing, _WeightsCacheNode}
end

const _WEIGHTS_CACHE_LOCK = ReentrantLock()
const _WEIGHTS_CACHE_MAX = 256
const _WEIGHTS_CACHE_MAX_BYTES = 256 * 1024 * 1024 # 256 MiB
const _WEIGHTS_CACHE_BYTES = Ref{Int}(0)
const _WEIGHTS_CACHE = Dict{Tuple{Any, DataType}, _WeightsCacheNode}()
const _WEIGHTS_LRU_HEAD = Ref{Union{Nothing, _WeightsCacheNode}}(nothing) # MRU
const _WEIGHTS_LRU_TAIL = Ref{Union{Nothing, _WeightsCacheNode}}(nothing) # LRU

@inline function _weights_lru_detach_locked!(node::_WeightsCacheNode)::Nothing
    p, n = node.prev, node.next
    if p === nothing
        _WEIGHTS_LRU_HEAD[] = n
    else
        p.next = n
    end
    if n === nothing
        _WEIGHTS_LRU_TAIL[] = p
    else
        n.prev = p
    end
    node.prev = nothing
    node.next = nothing
    return nothing
end

@inline function _weights_lru_push_front_locked!(node::_WeightsCacheNode)::Nothing
    h = _WEIGHTS_LRU_HEAD[]
    node.prev = nothing
    node.next = h
    if h === nothing
        _WEIGHTS_LRU_TAIL[] = node
    else
        h.prev = node
    end
    _WEIGHTS_LRU_HEAD[] = node
    return nothing
end

@inline function _weights_lru_touch_locked!(node::_WeightsCacheNode)::Nothing
    node === _WEIGHTS_LRU_HEAD[] && return nothing
    _weights_lru_detach_locked!(node)
    _weights_lru_push_front_locked!(node)
    return nothing
end

function _weights_lru_evict_locked!(max_entries::Int, max_bytes::Int)::Nothing
    while length(_WEIGHTS_CACHE) > max_entries || _WEIGHTS_CACHE_BYTES[] > max_bytes
        tail = _WEIGHTS_LRU_TAIL[]
        tail === nothing && break
        _weights_lru_detach_locked!(tail)
        delete!(_WEIGHTS_CACHE, tail.key)
        _WEIGHTS_CACHE_BYTES[] -= tail.bytes
    end
    return nothing
end

function _empty_weights_cache!()::Nothing
    lock(_WEIGHTS_CACHE_LOCK) do
        empty!(_WEIGHTS_CACHE)
        _WEIGHTS_LRU_HEAD[] = nothing
        _WEIGHTS_LRU_TAIL[] = nothing
        _WEIGHTS_CACHE_BYTES[] = 0
    end
    return nothing
end

function _weights_cache_bytes()::Int
    return lock(() -> _WEIGHTS_CACHE_BYTES[], _WEIGHTS_CACHE_LOCK)
end

function _build_host_innerweights(W::HomSpace, ::Type{RT}, n::Int) where {RT <: Real}
    w = zeros(RT, n)
    for (c, (_, r)) in pairs(blockstructure(W))
        w[r] .= convert(RT, dim(c))
    end
    return w
end

function _cached_host_innerweights(W::HomSpace, ::Type{RT}, n::Int)::Vector{RT} where {RT <: Real}
    key = (W, RT)
    cached = lock(_WEIGHTS_CACHE_LOCK) do
        node = get(_WEIGHTS_CACHE, key, nothing)
        if node !== nothing
            val = node.val
            if val isa Vector{RT} && length(val) == n
                _weights_lru_touch_locked!(node)
                return val
            end
        end
        return nothing
    end
    cached !== nothing && return cached::Vector{RT}

    # Build weights outside `_WEIGHTS_CACHE_LOCK` so concurrent threads are not blocked.
    w = _build_host_innerweights(W, RT, n)
    wbytes = sizeof(w)
    wbytes > _WEIGHTS_CACHE_MAX_BYTES && return w

    return lock(_WEIGHTS_CACHE_LOCK) do
        existing = get(_WEIGHTS_CACHE, key, nothing)
        if existing !== nothing
            val = existing.val
            if val isa Vector{RT} && length(val) == n
                _weights_lru_touch_locked!(existing)
                return val
            end
            _weights_lru_detach_locked!(existing)
            delete!(_WEIGHTS_CACHE, key)
            _WEIGHTS_CACHE_BYTES[] -= existing.bytes
        end
        _weights_lru_evict_locked!(_WEIGHTS_CACHE_MAX - 1, _WEIGHTS_CACHE_MAX_BYTES - wbytes)
        node = _WeightsCacheNode(key, w, wbytes, nothing, nothing)
        _WEIGHTS_CACHE[key] = node
        _weights_lru_push_front_locked!(node)
        _WEIGHTS_CACHE_BYTES[] += wbytes
        return w
    end
end

# ==============================================================================
# KrylovKit StridedBasis opt-in traits for Euclidean TensorMap
# ==============================================================================
#
# Guarded on `isdefined(KrylovKit, :flatstorage) && isdefined(KrylovKit, :StridedBasisSpec)`
# so loading this extension against registry KrylovKit 0.10.x (prior to v0.10.6
# pluggable-basis traits) is a clean no-op.
#
# Ownership / lifetime invariant (R-MEM10):
#   Callers must NEVER manually call `CUDA.unsafe_free!` or `tensorfree!` on a
#   `TensorMap` wrapping a `StridedBasis` column! On GPU, `wrapflat` wraps an offset
#   `CuVector` view derived from the parent `StridedBasis` matrix. `KrylovKit.release!`
#   guards against derived/shared views (`offset == 0`, full span, `rc == 1`), while
#   KrylovKit's internal `_release_colview!` hook drops only cached column-view handles
#   inside `_release_basis_storage!` before freeing `b.data`.
#
# Only `TensorMap` with `InnerProductStyle(t) === EuclideanInnerProduct()` opts
# in. `BlockTensorMap`, `SparseBlockTensorMap`, `AdjointTensorMap`,
# `DiagonalTensorMap`, `BraidingTensor`, and `NoInnerProduct` spaces inherit
# `flatstorage(::Any) = nothing` and fall back to `OrthonormalBasis`.

@static if isdefined(KrylovKit, :flatstorage) && isdefined(KrylovKit, :StridedBasisSpec)

function KrylovKit.flatstorage(t::TensorMap)
    InnerProductStyle(t) === EuclideanInnerProduct() || return nothing
    return t.data
end

function KrylovKit.flatcompatible(p::TensorMap, x::TensorMap)
    InnerProductStyle(p) === EuclideanInnerProduct() || return false
    return typeof(p) === typeof(x) && space(p) == space(x) && length(p.data) == length(x.data)
end
KrylovKit.flatcompatible(::TensorMap, ::Any) = false
KrylovKit.flatcompatible(::Any, ::TensorMap) = false

function KrylovKit.wrapflat(
        proto::TensorMap{T, S, N₁, N₂}, col::AbstractVector
    ) where {T, S <: IndexSpace, N₁, N₂}
    InnerProductStyle(proto) === EuclideanInnerProduct() ||
        throw(ArgumentError(
            "wrapflat(::TensorMap, col) requires EuclideanInnerProduct(), got $(InnerProductStyle(proto))"
        ))
    eltype(col) === T ||
        throw(ArgumentError(
            "column eltype $(eltype(col)) does not match TensorMap scalartype $T"
        ))
    length(col) == length(proto.data) ||
        throw(DimensionMismatch(
            "column length $(length(col)) != TensorMap data length $(length(proto.data))"
        ))
    if col isa SubArray
        throw(ArgumentError(
            "wrapflat(::TensorMap, col) rejects SubArray views: " *
            "TensorKit.StridedSubblocks discards SubArray offsets and would silently alias column 1."
        ))
    elseif col isa Vector{T}
        @static if VERSION >= v"1.11"
            off = Base.memoryrefoffset(col.ref)
            off == 1 || throw(ArgumentError(
                "wrapflat(::TensorMap, col::Vector) requires a zero-offset Vector " *
                "(Base.memoryrefoffset(col.ref) == 1, got $off): " *
                "TensorKit.StridedSubblocks discards array offsets and would silently alias column 1."
            ))
        else
            # On Julia 1.10, Vector has no Memory/memoryrefoffset; StridedBasis wraps
            # columns via `unsafe_wrap(Array, ptr, (n,); own = false)` which is zero-offset.
        end
        return TensorMap{T, S, N₁, N₂, Vector{T}}(col, space(proto))
    elseif col isa DenseVector{T}
        # Device / custom DenseVector passthrough (e.g. offset CuVector from view(CuMatrix, :, j)).
        # Invariant (R-MEM10): callers must never call CUDA.unsafe_free! on wrapped column TensorMaps.
        return TensorMap{T, S, N₁, N₂, typeof(col)}(col, space(proto))
    else
        throw(ArgumentError(
            "wrapflat(::TensorMap, col) requires a DenseVector{$T}, got $(typeof(col))"
        ))
    end
end

function KrylovKit.innerweights(t::TensorMap{T}) where {T}
    InnerProductStyle(t) === EuclideanInnerProduct() || return nothing
    if FusionStyle(sectortype(t)) isa UniqueFusion
        return nothing
    end
    RT = real(T)
    w_host = _cached_host_innerweights(space(t), RT, length(t.data))
    if t.data isa Vector{T}
        # Return an independent copy so callers cannot mutate the shared host cache.
        return copy(w_host)
    end
    w_dev = similar(t.data, RT, length(t.data))
    copyto!(w_dev, w_host)
    return w_dev
end

function KrylovKit.flatalloc(proto::TensorMap{T}, maxdim::Int) where {T}
    InnerProductStyle(proto) === EuclideanInnerProduct() ||
        throw(ArgumentError(
            "flatalloc(::TensorMap, maxdim) requires EuclideanInnerProduct(), got $(InnerProductStyle(proto))"
        ))
    M = similar(proto.data, T, length(proto.data), maxdim)
    if !(FusionStyle(sectortype(proto)) isa UniqueFusion)
        # Zero-initialize padding/gaps so 0.0 * NaN cannot poison weighted projections (R-MEM5).
        fill!(M, zero(T))
    end
    return M
end

end # @static if isdefined(KrylovKit, :flatstorage) && isdefined(KrylovKit, :StridedBasisSpec)

# ==============================================================================
# KrylovKit eager memory-release hooks for TensorMap
# ==============================================================================
#
# Guarded independently on `isdefined(KrylovKit, :release!)` and
# `isdefined(KrylovKit, :_release_colview!)` so loading against older KrylovKit
# 0.10.x (prior to eager-release hooks) remains a clean no-op.
#
# - `release!(t::TensorMap)` delegates to `TensorKit._release_owned_storage!(t.data)`
#   (zero-cost no-op on CPU; on CUDA frees only live, non-empty, offset-0, full-span,
#   `rc == 1` vectors). Derived/aliased views are never freed.
# - `_release_colview!(t::TensorMap)` delegates to `TensorKit._release_derived_storage!(t.data)`
#   (zero-cost no-op on CPU; on CUDA drops only derived column-view `DataRef` handles
#   inside `StridedBasis` teardown, never an independently owned `rc == 1` vector).
# - `AdjointTensorMap` is a lazy non-owning wrapper around `parent(t)` (`similar` /
#   `zerovector` / `scale` / `add` on an `AdjointTensorMap` allocate a fresh `TensorMap`),
#   so both hooks are explicit no-ops to avoid freeing an aliased caller parent if a
#   linear operator returns `v'`.

@static if isdefined(KrylovKit, :release!)
    @inline function KrylovKit.release!(t::TensorMap)
        TensorKit._release_owned_storage!(t.data)
        return nothing
    end
    @inline KrylovKit.release!(::AdjointTensorMap) = nothing
end

@static if isdefined(KrylovKit, :_release_colview!)
    @inline function KrylovKit._release_colview!(t::TensorMap)
        TensorKit._release_derived_storage!(t.data)
        return nothing
    end
    @inline KrylovKit._release_colview!(::AdjointTensorMap) = nothing
end

@static if isdefined(KrylovKit, :_releases_storage)
    @inline KrylovKit._releases_storage(t::TensorMap) = TensorKit._has_releasable_storage(t.data)
    @inline KrylovKit._releases_storage(::AdjointTensorMap) = false
end

end # module TensorKitKrylovKitExt
