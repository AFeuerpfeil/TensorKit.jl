# -----------------------------------------------------------------------------
# Stream-Safe Cache, Scalar Table, Graph-Pinning & Reclaim for Grouped GEMM
# -----------------------------------------------------------------------------

const _GEMM_SMALL_MAX_DIM = 64
const _GEMM_TILE = 16
# Large-block shape groups (every block has `max(m, n, k) > _GEMM_SMALL_MAX_DIM`) with at most this many
# members are dispatched as direct per-block `cublasGemmEx` calls (`_GemmPlan.singles`), skipping the
# pointer-scratch patch kernel + `cublasGemmBatchedEx`; larger groups stay batched (`_GemmPlan.buckets`).
const _GEMM_DIRECT_MAX_COUNT = 2
const _GEMM_SUPPORTED_T = Union{Float32, ComplexF32, Float64, ComplexF64}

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

struct _GemmTileDesc
    desc_idx::Int32
    m0::Int32
    n0::Int32
end

struct _GemmBatchBucket
    m::Int32
    n::Int32
    k::Int32
    lda::Int32
    ldb::Int32
    ldc::Int32
    start_idx::Int
    count::Int
end

# Pointer-identity cache key for `blockstructure(W)` `Dictionary` objects.
# `TensorKit.blockstructure(W)` wraps the memoized `sectorstructure(W).blocksectors` (`Indices`)
# and `degeneracystructure(W).blockstructure` (`Vector`) inside a fresh `Dictionary`, so keying
# by `===` on those underlying backing objects gives O(1) lookup with zero hashing of sector
# contents. Strong references keep the backing objects alive while cached so `objectid` / `===`
# can never alias freed addresses; `empty_globalcaches!()` clears unpinned entries alongside
# `MemoizationKit`'s caches.
struct _DenseGemmKey
    kA::Any
    vA::Any
    kB::Any
    vB::Any
    kC::Any
    vC::Any
    adjA::Bool
    adjB::Bool
    T::DataType
    cid::UInt
end

@inline function _bs_identity(bs)
    if bs isa Dictionary{Trivial}
        # `blocksectors(W)` for `Trivial` returns a `OneOrNoneIterator`, so `blockstructure(W)`
        # allocates a fresh `Indices{Trivial}` wrapper every call; key by its single `isbits` entry.
        return (Trivial, isempty(bs) ? nothing : first(bs)), nothing
    elseif bs isa Dictionary
        return getfield(bs, :indices), getfield(bs, :values)
    end
    return bs, nothing
end

@inline function _make_dense_gemm_key(bsA, bsB, bsC, adjA::Bool, adjB::Bool, ::Type{T}, cid::UInt) where {T}
    kA, vA = _bs_identity(bsA)
    kB, vB = _bs_identity(bsB)
    kC, vC = _bs_identity(bsC)
    return _DenseGemmKey(kA, vA, kB, vB, kC, vC, adjA, adjB, T, cid)
end

@inline function Base.hash(k::_DenseGemmKey, h::UInt)
    h = hash(objectid(k.kA), h)
    h = hash(objectid(k.vA), h)
    h = hash(objectid(k.kB), h)
    h = hash(objectid(k.vB), h)
    h = hash(objectid(k.kC), h)
    h = hash(objectid(k.vC), h)
    h = hash(k.adjA, h)
    h = hash(k.adjB, h)
    h = hash(k.T, h)
    return hash(k.cid, h)
end

@inline function Base.isequal(a::_DenseGemmKey, b::_DenseGemmKey)
    return a.kA === b.kA && a.vA === b.vA &&
        a.kB === b.kB && a.vB === b.vB &&
        a.kC === b.kC && a.vC === b.vC &&
        a.adjA === b.adjA && a.adjB === b.adjB &&
        a.T === b.T && a.cid === b.cid
end

mutable struct _GemmPlan
    ctx::CUDA.CuContext
    supported::Bool  # shared with `MPSKitCUDAExt` (e.g. `mul_front!` unsupported-shape sentinel)
    small_descs::Union{Nothing, CuVector{GemmBlockDesc}}
    small_tiles::Union{Nothing, CuVector{_GemmTileDesc}}
    zero_descs::Union{Nothing, CuVector{GemmBlockDesc}}
    zero_max_tiles::Int
    large_descs::Union{Nothing, CuVector{GemmBlockDesc}}
    buckets::Vector{_GemmBatchBucket}
    singles::Vector{GemmBlockDesc}  # host-only direct `cublasGemmEx` blocks (exact `Int64` offsets)
    max_dim::Int
    pinned_for_graph::Bool
    pinned_streams::Union{Nothing, Vector{Tuple{UInt64, WeakRef}}}
    last_used::UInt64
    in_flight::Int
end

mutable struct _GemmPtrScratch
    ctx::CUDA.CuContext
    ptrA::CuVector{UInt64}
    ptrB::CuVector{UInt64}
    ptrC::CuVector{UInt64}
    pinned_for_graph::Bool
    pinned_stream::Union{Nothing, WeakRef}
    last_used::UInt64
    in_flight::Int
end

mutable struct _GemmScalarEntry
    ctx::CUDA.CuContext
    ref::Any
    pinned_for_graph::Bool
    pinned_streams::Union{Nothing, Vector{Tuple{UInt64, WeakRef}}}
    last_used::UInt64
end

const _TK_GEMM_LOCK = ReentrantLock()
const _TK_GEMM_LRU_TICK = Ref(UInt64(0))
@inline _next_gemm_tick_locked!()::UInt64 = (_TK_GEMM_LRU_TICK[] += UInt64(1))
const _TK_GEMM_CACHE = Dict{Any, _GemmPlan}()
const _TK_GEMM_CACHE_CAP = 4096
const _TK_GEMM_PTR_SCRATCH = Dict{Tuple{UInt, UInt64}, _GemmPtrScratch}()
const _TK_GEMM_PTR_CAP = 256
const _TK_GEMM_SCALAR_REFS = Dict{Tuple{UInt, DataType, Any}, _GemmScalarEntry}()
const _TK_GEMM_SCALAR_CAP = 256
const _TK_GEMM_SCALAR_SEEDED = Set{Tuple{UInt, DataType}}()
const _GRAPH_PINNED_REFS = Dict{UInt, Tuple{CUDA.CuContext, Vector{Tuple{UInt64, Union{Nothing, WeakRef}, Any}}}}()
# Evicted/replaced entries that were still `in_flight` or whose context could not be synced
# (e.g. during capture); drained on the next safe `_reclaim_gemm_cache!`.
const _DEFERRED_GEMM_VICTIMS = Any[]
const _TK_ALLOC_STREAM_LOCK = ReentrantLock()
const _TK_ALLOC_STREAMS = Dict{UInt, Tuple{CUDA.CuContext, CUDA.CuStream}}()
const _TK_STREAM_ID_LOCK = ReentrantLock()
const _TK_STREAM_IDS = Dict{UInt, Tuple{WeakRef, UInt64}}()

# Context/stream/scalar helpers below are also shared with `MPSKitCUDAExt`.
@inline function _cuda_ctx()
    return isdefined(CUDA, :context) ? CUDA.context() : CUDA.current_context()
end
@inline _gemm_ctx_id(ctx::CUDA.CuContext)::UInt = UInt(Base.unsafe_convert(CUDA.CUDACore.CUcontext, ctx))
@inline _cuda_ctx_id()::UInt = _gemm_ctx_id(_cuda_ctx())
@inline function _cuda_ctx_isvalid(ctx::CUDA.CuContext)::Bool
    cc = CUDA.CUDACore
    return isdefined(cc, :isvalid) ? cc.isvalid(ctx) : true
end
@inline _is_gemm_capturing()::Bool = CUDA.CUDACore.is_capturing()

function _gemm_stream_id(st::CUDA.CuStream = CUDA.stream())::UInt64
    oid = objectid(st)
    cached = lock(_TK_STREAM_ID_LOCK) do
        entry = get(_TK_STREAM_IDS, oid, nothing)
        (entry !== nothing && entry[1].value === st) ? entry[2] : UInt64(0)
    end
    cached != UInt64(0) && return cached
    CUDA.CUDACore.isvalid(st) || return UInt64(0)
    # Never invoke cuStreamGetId during active capture (it invalidates CUDA stream capture).
    CUDA.CUDACore.is_capturing(st) && return UInt64(0)
    uid = isdefined(CUDA.CUDACore, :unique_id) ?
        UInt64(CUDA.CUDACore.unique_id(st)) :
        UInt64(Base.unsafe_convert(CUDA.CUDACore.CUstream, st))
    uid == UInt64(0) && return UInt64(0)
    lock(_TK_STREAM_ID_LOCK) do
        if length(_TK_STREAM_IDS) > 64
            filter!(p -> _is_stream_live(p.second[1]), _TK_STREAM_IDS)
        end
        _TK_STREAM_IDS[oid] = (WeakRef(st), uid)
    end
    return uid
end
@inline _cuda_stream_id()::UInt = UInt(_gemm_stream_id())

@inline _gemm_scalar(::Type{T}, x::Number) where {T} = convert(T, x)
@inline _gemm_scalar(::Type{T}, ::TensorOperations.One) where {T} = one(T)
@inline _gemm_scalar(::Type{T}, ::TensorOperations.Zero) where {T} = zero(T)
@inline _norm_gemm_scalar(val::T) where {T <: _GEMM_SUPPORTED_T} = val + zero(T)
@inline _gemm_device_id(data::CuArray)::Int = Int(CUDA.deviceid(CUDA.device(data)))
@inline _with_gemm_dev(f::F, did::Int) where {F} =
    Int(CUDA.deviceid(CUDA.device())) == did ? f() : CUDA.device!(f, did)
@inline _gemm_compute_type(::Type{T}) where {T <: Union{Float32, ComplexF32}} = CUDA.cuBLAS.CUBLAS_COMPUTE_32F
@inline _gemm_compute_type(::Type{T}) where {T <: Union{Float64, ComplexF64}} = CUDA.cuBLAS.CUBLAS_COMPUTE_64F
@inline _is_common_gemm_scalar(v) = iszero(v) || v == one(v) || v == convert(typeof(v), -1)

@inline _raw_cu_ptr(a::CuArray{T}) where {T} = convert(CuPtr{T}, a.data[].mem) + a.offset
@inline _raw_cu_ptr(r::CUDA.CUDACore.CuRefValue{T}) where {T} = convert(CuPtr{T}, r.buf.mem)
@inline _raw_cu_ptr(x) = x

@inline function _drain_retired_streams!()::Nothing
    CUDA.functional() && !_is_gemm_capturing() && isdefined(CUDA.CUDACore, :drain_retired) && CUDA.CUDACore.drain_retired()
    return nothing
end

@inline _is_stream_live(wr::Union{Nothing, WeakRef})::Bool =
    wr === nothing || ((s = wr.value) isa CUDA.CuStream && CUDA.CUDACore.isvalid(s))

@inline function _is_stream_entry_live_other(
        entry_sid::UInt64,
        wr::Union{Nothing, WeakRef},
        sid::UInt64,
        stream::Union{Nothing, CUDA.CuStream} = nothing,
    )::Bool
    _is_stream_live(wr) || return false
    (sid != UInt64(0) && entry_sid == sid) && return false
    (stream !== nothing && wr !== nothing && wr.value === stream) && return false
    return true
end

# Capture-stream lifetime contract: pinned entries track capture streams via `WeakRef` so
# GC'd dead streams do not leak cache entries forever. Callers MUST keep the capture
# `CuStream` strongly referenced for the lifetime of any instantiated `CuGraphExec` (or
# explicitly unpin via `TensorKit._unpin_gpu_gemm_stream!(stream)` once the graph is freed).
@inline function _is_entry_pinned(e::_GemmPtrScratch)::Bool
    e.pinned_for_graph || return false
    _is_stream_live(e.pinned_stream) && return true
    e.pinned_for_graph = false
    e.pinned_stream = nothing
    return false
end

function _is_entry_pinned(e::Union{_GemmPlan, _GemmScalarEntry})::Bool
    e.pinned_for_graph || return false
    ws = e.pinned_streams
    ws === nothing && return true
    any(p -> _is_stream_live(p[2]), ws) && return true
    e.pinned_for_graph = false
    e.pinned_streams = nothing
    return false
end

@inline _is_entry_busy(e::Union{_GemmPlan, _GemmPtrScratch})::Bool = e.in_flight > 0
@inline _is_entry_busy(::Any)::Bool = false

function _acquire_gemm_plan!(p::_GemmPlan)::Nothing
    lock(_TK_GEMM_LOCK) do
        p.in_flight += 1
    end
    return nothing
end

function _release_gemm_plan!(p::_GemmPlan)::Nothing
    lock(_TK_GEMM_LOCK) do
        p.in_flight > 0 && (p.in_flight -= 1)
    end
    return nothing
end

function _acquire_ptr_scratch!(ps::_GemmPtrScratch)::Nothing
    lock(_TK_GEMM_LOCK) do
        ps.in_flight += 1
    end
    return nothing
end

function _release_ptr_scratch!(ps::_GemmPtrScratch)::Nothing
    lock(_TK_GEMM_LOCK) do
        ps.in_flight > 0 && (ps.in_flight -= 1)
    end
    return nothing
end

# Requires the caller to hold `_TK_GEMM_LOCK`. See `_is_entry_pinned` for the stream-lifetime contract.
function _pin_shared_entry_locked!(e::Union{_GemmPlan, _GemmScalarEntry}, st::CUDA.CuStream, sid::UInt64)::Nothing
    e.pinned_for_graph = true
    ws = e.pinned_streams
    if ws === nothing
        e.pinned_streams = Tuple{UInt64, WeakRef}[(sid, WeakRef(st))]
        return nothing
    end
    filter!(p -> _is_stream_live(p[2]), ws)
    any(p -> (sid != UInt64(0) && p[1] == sid) || p[2].value === st, ws) || push!(ws, (sid, WeakRef(st)))
    return nothing
end

function _unpin_shared_entry_stream_locked!(
        e::Union{_GemmPlan, _GemmScalarEntry},
        sid::UInt64,
        stream::Union{Nothing, CUDA.CuStream} = nothing,
    )::Nothing
    (e.pinned_for_graph && e.pinned_streams !== nothing) || return nothing
    ws = e.pinned_streams
    filter!(p -> _is_stream_entry_live_other(p[1], p[2], sid, stream), ws)
    if isempty(ws)
        e.pinned_for_graph = false
        e.pinned_streams = nothing
    end
    return nothing
end

function _get_alloc_stream(ctx::CUDA.CuContext)::CUDA.CuStream
    cid = _gemm_ctx_id(ctx)
    return lock(_TK_ALLOC_STREAM_LOCK) do
        entry = get(_TK_ALLOC_STREAMS, cid, nothing)
        if entry !== nothing && entry[1] == ctx &&
                CUDA.CUDACore.isvalid(entry[1]) && CUDA.CUDACore.isvalid(entry[2])
            return entry[2]
        end
        filter!(p -> CUDA.CUDACore.isvalid(p.second[1]) && CUDA.CUDACore.isvalid(p.second[2]), _TK_ALLOC_STREAMS)
        s = _cuda_ctx() == ctx ?
            CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING) :
            CUDA.CUDACore.context!(() -> CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING), ctx)
        _TK_ALLOC_STREAMS[cid] = (ctx, s)
        return s
    end
end

function _alloc_on_helper_stream(f::F, ctx::CUDA.CuContext = _cuda_ctx()) where {F}
    hs = _get_alloc_stream(ctx)
    res = CUDA.stream() == hs ? f() : CUDA.stream!(f, hs)
    CUDA.synchronize(hs)
    return res
end

@inline function _upload_uncached(vec::Vector{X})::CuVector{X} where {X}
    cu = CuVector{X}(undef, length(vec))
    isempty(vec) || copyto!(cu, vec)
    return cu
end

function _pin_graph_ref_locked!(ctx::CUDA.CuContext, sid::UInt64, wr::Union{Nothing, WeakRef}, obj)::Nothing
    slot = get!(() -> (ctx, Tuple{UInt64, Union{Nothing, WeakRef}, Any}[]), _GRAPH_PINNED_REFS, _gemm_ctx_id(ctx))
    push!(slot[2], (sid, wr, obj))
    return nothing
end

function _ensure_gemm_scalars_seeded!(ctx::CUDA.CuContext, ::Type{T})::Nothing where {T <: _GEMM_SUPPORTED_T}
    cid = _gemm_ctx_id(ctx)
    lock(() -> (cid, T) in _TK_GEMM_SCALAR_SEEDED, _TK_GEMM_LOCK) && return nothing
    _is_gemm_capturing() && return nothing
    vals = (zero(T), one(T), convert(T, -1))
    refs = _alloc_on_helper_stream(() -> (CUDA.CuRef{T}(vals[1]), CUDA.CuRef{T}(vals[2]), CUDA.CuRef{T}(vals[3])), ctx)
    victims, dead_gr = lock(_TK_GEMM_LOCK) do
        dgr = _prune_dead_gemm_caches_locked!()
        for i in 1:3
            k = (cid, T, vals[i])
            existing = get(_TK_GEMM_SCALAR_REFS, k, nothing)
            if existing === nothing || !CUDA.CUDACore.isvalid(existing.ctx)
                _TK_GEMM_SCALAR_REFS[k] = _GemmScalarEntry(ctx, refs[i], false, nothing, _next_gemm_tick_locked!())
            end
        end
        push!(_TK_GEMM_SCALAR_SEEDED, (cid, T))
        (_trim_gemm_scalars_locked!(_TK_GEMM_SCALAR_CAP), dgr)
    end
    _sync_and_free_gemm_victims!(; scalars = victims, graph_refs = dead_gr)
    return nothing
end

function _gemm_scalar_ref(ctx::CUDA.CuContext, ::Type{T}, val::T) where {T <: _GEMM_SUPPORTED_T}
    cid = _gemm_ctx_id(ctx)
    vnorm = _norm_gemm_scalar(val)
    key = (cid, T, vnorm)
    st = CUDA.stream()
    capturing = _is_gemm_capturing()
    sid = _gemm_stream_id(st)
    hit = lock(_TK_GEMM_LOCK) do
        e = get(_TK_GEMM_SCALAR_REFS, key, nothing)
        if e !== nothing && CUDA.CUDACore.isvalid(e.ctx)
            e.last_used = _next_gemm_tick_locked!()
            capturing && _pin_shared_entry_locked!(e, st, sid)
            return e.ref
        end
        return nothing
    end
    hit !== nothing && return hit
    capturing && throw(
        ErrorException(
            "TensorKit: GEMM scalar cache miss during CUDA stream capture for $T($vnorm) (warm up outside capture first)"
        )
    )
    _ensure_gemm_scalars_seeded!(ctx, T)
    hit2 = lock(_TK_GEMM_LOCK) do
        e = get(_TK_GEMM_SCALAR_REFS, key, nothing)
        if e !== nothing && CUDA.CUDACore.isvalid(e.ctx)
            e.last_used = _next_gemm_tick_locked!()
            return e.ref
        end
        return nothing
    end
    hit2 !== nothing && return hit2
    ref = _alloc_on_helper_stream(() -> CUDA.CuRef{T}(vnorm), ctx)
    res, victims, dead_gr = lock(_TK_GEMM_LOCK) do
        dgr = _prune_dead_gemm_caches_locked!()
        existing = get(_TK_GEMM_SCALAR_REFS, key, nothing)
        if existing !== nothing && CUDA.CUDACore.isvalid(existing.ctx)
            existing.last_used = _next_gemm_tick_locked!()
            return (existing.ref, nothing, dgr)
        end
        ev = _trim_gemm_scalars_locked!(_TK_GEMM_SCALAR_CAP - 1)
        _TK_GEMM_SCALAR_REFS[key] = _GemmScalarEntry(ctx, ref, false, nothing, _next_gemm_tick_locked!())
        return (ref, ev, dgr)
    end
    _sync_and_free_gemm_victims!(; scalars = victims, graph_refs = dead_gr)
    return res
end

function _get_ptr_scratch(ctx::CUDA.CuContext, nl::Int; lease::Bool = false)::_GemmPtrScratch
    st = CUDA.stream()
    sid = _gemm_stream_id(st)
    capturing = _is_gemm_capturing()
    # Reject `sid == 0` during capture before querying the cache so an unwarmed capturing
    # stream can never alias `(cid, UInt64(0))`.
    if capturing && sid == UInt64(0)
        throw(
            ErrorException(
                "TensorKit: GEMM pointer scratch miss during CUDA stream capture (needed $nl, warm up outside capture first)"
            )
        )
    end
    key = (_gemm_ctx_id(ctx), sid)
    hit = lock(_TK_GEMM_LOCK) do
        ps = get(_TK_GEMM_PTR_SCRATCH, key, nothing)
        if ps !== nothing && CUDA.CUDACore.isvalid(ps.ctx) && length(ps.ptrA) >= nl
            ps.last_used = _next_gemm_tick_locked!()
            if capturing
                ps.pinned_for_graph = true
                ps.pinned_stream = WeakRef(st)
            elseif ps.pinned_stream !== nothing && !_is_stream_live(ps.pinned_stream)
                ps.pinned_for_graph = false
                ps.pinned_stream = nothing
            end
            lease && (ps.in_flight += 1)
            return ps
        end
        return nothing
    end
    hit !== nothing && return hit
    capturing && throw(
        ErrorException(
            "TensorKit: GEMM pointer scratch miss during CUDA stream capture (needed $nl, warm up outside capture first)"
        )
    )
    _drain_retired_streams!()
    cap = max(64, nextpow(2, nl))
    pA, pB, pC = _alloc_on_helper_stream(
        () -> (CuVector{UInt64}(undef, cap), CuVector{UInt64}(undef, cap), CuVector{UInt64}(undef, cap)), ctx,
    )
    fresh = _GemmPtrScratch(ctx, pA, pB, pC, false, nothing, UInt64(0), 0)
    res, replaced, evicted, discard, dead_gr = lock(_TK_GEMM_LOCK) do
        dgr = _prune_dead_gemm_caches_locked!()
        existing = get(_TK_GEMM_PTR_SCRATCH, key, nothing)
        rep = nothing
        if existing !== nothing && CUDA.CUDACore.isvalid(existing.ctx)
            if length(existing.ptrA) >= nl
                existing.last_used = _next_gemm_tick_locked!()
                lease && (existing.in_flight += 1)
                return (existing, nothing, nothing, fresh, dgr)
            end
            if _is_entry_pinned(existing)
                _pin_graph_ref_locked!(
                    existing.ctx, sid, existing.pinned_stream, (existing.ptrA, existing.ptrB, existing.ptrC),
                )
            elseif _is_entry_busy(existing)
                push!(_DEFERRED_GEMM_VICTIMS, existing)
            else
                rep = existing
            end
        end
        ev = haskey(_TK_GEMM_PTR_SCRATCH, key) ? nothing :
            _evict_unpinned_to_cap_locked!(_TK_GEMM_PTR_SCRATCH, _TK_GEMM_PTR_CAP - 1, _GemmPtrScratch)
        fresh.last_used = _next_gemm_tick_locked!()
        lease && (fresh.in_flight += 1)
        _TK_GEMM_PTR_SCRATCH[key] = fresh
        return (fresh, rep, ev, nothing, dgr)
    end
    try
        discard !== nothing && _free_ptr_scratch!(discard)
        if replaced !== nothing
            _with_valid_ctx(() -> CUDA.synchronize(st), replaced.ctx)
            _free_ptr_scratch!(replaced)
            dead_gr !== nothing && _sync_and_free_gemm_victims!(; graph_refs = dead_gr)
        else
            _sync_and_free_gemm_victims!(; ptrs = evicted, graph_refs = dead_gr)
        end
    catch
        lease && _release_ptr_scratch!(res)
        rethrow()
    end
    return res
end

function _lookup_gemm_plan(
        key,
        st::CUDA.CuStream = CUDA.stream(),
        capturing::Bool = _is_gemm_capturing(),
        sid::UInt64 = _gemm_stream_id(st);
        lease::Bool = false,
    )::Union{Nothing, _GemmPlan}
    return lock(_TK_GEMM_LOCK) do
        p = get(_TK_GEMM_CACHE, key, nothing)
        if p !== nothing && CUDA.CUDACore.isvalid(p.ctx)
            p.last_used = _next_gemm_tick_locked!()
            capturing && _pin_shared_entry_locked!(p, st, sid)
            lease && (p.in_flight += 1)
            return p
        end
        return nothing
    end
end

function _cache_gemm_plan!(key, plan::_GemmPlan; lease::Bool = false)::_GemmPlan
    res, evicted, discard, dead_gr = lock(_TK_GEMM_LOCK) do
        dgr = _prune_dead_gemm_caches_locked!()
        existing = get(_TK_GEMM_CACHE, key, nothing)
        if existing !== nothing && CUDA.CUDACore.isvalid(existing.ctx)
            existing.last_used = _next_gemm_tick_locked!()
            lease && (existing.in_flight += 1)
            return (existing, nothing, plan, dgr)
        end
        ev = _evict_unpinned_to_cap_locked!(_TK_GEMM_CACHE, _TK_GEMM_CACHE_CAP - 1, _GemmPlan)
        plan.last_used = _next_gemm_tick_locked!()
        lease && (plan.in_flight += 1)
        _TK_GEMM_CACHE[key] = plan
        return (plan, ev, nothing, dgr)
    end
    try
        discard !== nothing && _free_gemm_plan!(discard)
        _sync_and_free_gemm_victims!(; plans = evicted, graph_refs = dead_gr)
    catch
        lease && _release_gemm_plan!(res)
        rethrow()
    end
    return res
end

# -----------------------------------------------------------------------------
# Stream-Safe Synchronization, Eviction & Reclaim for Grouped GEMM Caches
# -----------------------------------------------------------------------------

function _with_valid_ctx(f::F, ctx::CUDA.CuContext) where {F}
    CUDA.CUDACore.isvalid(ctx) || return nothing
    _cuda_ctx() == ctx && return f()
    return CUDA.CUDACore.context!(f, ctx)
end

function _collect_valid_ctxs!(ctxs::Vector{CUDA.CuContext}, entries)::Nothing
    for e in entries
        ctx = e.ctx
        if CUDA.CUDACore.isvalid(ctx) && !any(c -> c == ctx, ctxs)
            push!(ctxs, ctx)
        end
    end
    return nothing
end

function _sync_context!(ctx::CUDA.CuContext)::Bool
    (CUDA.functional() && CUDA.CUDACore.isvalid(ctx)) || return false
    res = _with_valid_ctx(ctx) do
        CUDA.CUDACore.is_capturing() && return false
        CUDA.device_synchronize()
        return true
    end
    return res === true
end

function _safe_unsafe_free!(v)::Nothing
    v === nothing && return nothing
    try
        CUDA.unsafe_free!(v)
    catch e
        e isa CUDA.CuError || rethrow()
    end
    return nothing
end

function _free_gemm_plan!(p::_GemmPlan)::Nothing
    _with_valid_ctx(p.ctx) do
        foreach(_safe_unsafe_free!, (p.small_descs, p.small_tiles, p.zero_descs, p.large_descs))
    end
    return nothing
end

function _free_ptr_scratch!(ps::_GemmPtrScratch)::Nothing
    _with_valid_ctx(ps.ctx) do
        foreach(_safe_unsafe_free!, (ps.ptrA, ps.ptrB, ps.ptrC))
    end
    return nothing
end

function _free_graph_ref!(obj)::Nothing
    if obj isa Tuple
        foreach(_safe_unsafe_free!, obj)
    else
        _safe_unsafe_free!(obj)
    end
    return nothing
end

@inline _victim_ctx(v::Union{_GemmPlan, _GemmPtrScratch, _GemmScalarEntry}) = v.ctx
@inline _victim_ctx(v::Tuple{CUDA.CuContext, Any}) = v[1]

function _defer_valid_victims!(;
        plans = nothing,
        ptrs = nothing,
        scalars = nothing,
        graph_refs = nothing,
    )::Nothing
    lock(_TK_GEMM_LOCK) do
        if plans !== nothing
            for p in plans
                CUDA.CUDACore.isvalid(p.ctx) && push!(_DEFERRED_GEMM_VICTIMS, p)
            end
        end
        if ptrs !== nothing
            for ps in ptrs
                CUDA.CUDACore.isvalid(ps.ctx) && push!(_DEFERRED_GEMM_VICTIMS, ps)
            end
        end
        if scalars !== nothing
            for sc in scalars
                CUDA.CUDACore.isvalid(sc.ctx) && push!(_DEFERRED_GEMM_VICTIMS, sc)
            end
        end
        if graph_refs !== nothing
            for gr in graph_refs
                CUDA.CUDACore.isvalid(gr[1]) && push!(_DEFERRED_GEMM_VICTIMS, gr)
            end
        end
    end
    return nothing
end

function _sync_and_free_gemm_victims!(;
        plans::Union{Nothing, Vector{_GemmPlan}} = nothing,
        ptrs::Union{Nothing, Vector{_GemmPtrScratch}} = nothing,
        scalars::Union{Nothing, Vector{_GemmScalarEntry}} = nothing,
        graph_refs::Union{Nothing, Vector{Tuple{CUDA.CuContext, Any}}} = nothing,
    )::Nothing
    has_p = plans !== nothing && !isempty(plans)
    has_s = ptrs !== nothing && !isempty(ptrs)
    has_sc = scalars !== nothing && !isempty(scalars)
    has_gr = graph_refs !== nothing && !isempty(graph_refs)
    (has_p || has_s || has_sc || has_gr) || return nothing
    CUDA.functional() || return nothing
    if _is_gemm_capturing()
        _defer_valid_victims!(; plans, ptrs, scalars, graph_refs)
        return nothing
    end
    ctxs = CUDA.CuContext[]
    has_p && _collect_valid_ctxs!(ctxs, plans)
    has_s && _collect_valid_ctxs!(ctxs, ptrs)
    has_sc && _collect_valid_ctxs!(ctxs, scalars)
    if has_gr
        for (ctx, _) in graph_refs
            if CUDA.CUDACore.isvalid(ctx) && !any(c -> c == ctx, ctxs)
                push!(ctxs, ctx)
            end
        end
    end
    isempty(ctxs) && return nothing
    synced = CUDA.CuContext[]
    GC.@preserve plans ptrs scalars graph_refs begin
        for ctx in ctxs
            _sync_context!(ctx) && push!(synced, ctx)
        end
    end
    free_p = has_p ? _GemmPlan[] : nothing
    free_s = has_s ? _GemmPtrScratch[] : nothing
    free_gr = has_gr ? Tuple{CUDA.CuContext, Any}[] : nothing
    lock(_TK_GEMM_LOCK) do
        if has_p
            for p in plans
                CUDA.CUDACore.isvalid(p.ctx) || continue
                if any(c -> c == p.ctx, synced) && !_is_entry_busy(p)
                    push!(free_p, p)
                else
                    push!(_DEFERRED_GEMM_VICTIMS, p)
                end
            end
        end
        if has_s
            for ps in ptrs
                CUDA.CUDACore.isvalid(ps.ctx) || continue
                if any(c -> c == ps.ctx, synced) && !_is_entry_busy(ps)
                    push!(free_s, ps)
                else
                    push!(_DEFERRED_GEMM_VICTIMS, ps)
                end
            end
        end
        if has_sc
            for sc in scalars
                CUDA.CUDACore.isvalid(sc.ctx) || continue
                any(c -> c == sc.ctx, synced) || push!(_DEFERRED_GEMM_VICTIMS, sc)
            end
        end
        if has_gr
            for gr in graph_refs
                CUDA.CUDACore.isvalid(gr[1]) || continue
                if any(c -> c == gr[1], synced)
                    push!(free_gr, gr)
                else
                    push!(_DEFERRED_GEMM_VICTIMS, gr)
                end
            end
        end
    end
    if free_p !== nothing
        for p in free_p
            _free_gemm_plan!(p)
        end
    end
    if free_s !== nothing
        for ps in free_s
            _free_ptr_scratch!(ps)
        end
    end
    if free_gr !== nothing
        for (ctx, obj) in free_gr
            _with_valid_ctx(() -> _free_graph_ref!(obj), ctx)
        end
    end
    return nothing
end

function _prune_dead_gemm_caches_locked!()::Union{Nothing, Vector{Tuple{CUDA.CuContext, Any}}}
    filter!(p -> CUDA.CUDACore.isvalid(p.second.ctx), _TK_GEMM_CACHE)
    filter!(p -> CUDA.CUDACore.isvalid(p.second.ctx), _TK_GEMM_PTR_SCRATCH)
    dead_cids = nothing
    for (k, e) in collect(_TK_GEMM_SCALAR_REFS)
        if !CUDA.CUDACore.isvalid(e.ctx)
            delete!(_TK_GEMM_SCALAR_REFS, k)
            dead_cids === nothing && (dead_cids = Set{UInt}())
            push!(dead_cids, k[1])
        end
    end
    dead_cids === nothing || filter!(st -> !(st[1] in dead_cids), _TK_GEMM_SCALAR_SEEDED)
    dead_graph_refs = nothing
    capturing = CUDA.functional() && _is_gemm_capturing()
    for (cid, (ctx, refs)) in collect(_GRAPH_PINNED_REFS)
        if !CUDA.CUDACore.isvalid(ctx)
            delete!(_GRAPH_PINNED_REFS, cid)
        elseif !capturing
            keep = Tuple{UInt64, Union{Nothing, WeakRef}, Any}[]
            for item in refs
                if _is_stream_live(item[2])
                    push!(keep, item)
                else
                    dead_graph_refs === nothing && (dead_graph_refs = Tuple{CUDA.CuContext, Any}[])
                    push!(dead_graph_refs, (ctx, item[3]))
                end
            end
            if isempty(keep)
                delete!(_GRAPH_PINNED_REFS, cid)
            elseif length(keep) != length(refs)
                _GRAPH_PINNED_REFS[cid] = (ctx, keep)
            end
        end
    end
    filter!(v -> CUDA.CUDACore.isvalid(_victim_ctx(v)), _DEFERRED_GEMM_VICTIMS)
    return dead_graph_refs
end

function _find_unpinned_key(dict::Dict; skip_common::Bool = false)
    oldest_k = nothing
    oldest_t = typemax(UInt64)
    for (k, v) in dict
        if !_is_entry_pinned(v) && !_is_entry_busy(v) && (!skip_common || !_is_common_gemm_scalar(k[3])) &&
                (oldest_k === nothing || v.last_used < oldest_t)
            oldest_t = v.last_used
            oldest_k = k
        end
    end
    return oldest_k
end

function _evict_unpinned_to_cap_locked!(dict::Dict, target::Int, ::Type{V})::Union{Nothing, Vector{V}} where {V}
    victims = nothing
    while length(dict) > target
        victim = _find_unpinned_key(dict)
        victim === nothing && break
        victims === nothing && (victims = V[])
        push!(victims, pop!(dict, victim))
    end
    return victims
end

function _trim_gemm_scalars_locked!(target::Int)::Union{Nothing, Vector{_GemmScalarEntry}}
    victims = nothing
    while length(_TK_GEMM_SCALAR_REFS) > target
        victim = _find_unpinned_key(_TK_GEMM_SCALAR_REFS; skip_common = true)
        victim === nothing && (victim = _find_unpinned_key(_TK_GEMM_SCALAR_REFS))
        victim === nothing && break
        victims === nothing && (victims = _GemmScalarEntry[])
        push!(victims, pop!(_TK_GEMM_SCALAR_REFS, victim))
        _is_common_gemm_scalar(victim[3]) && delete!(_TK_GEMM_SCALAR_SEEDED, (victim[1], victim[2]))
    end
    return victims
end

function _unpin_gemm_graph_stream!(sid::UInt64, stream::Union{Nothing, CUDA.CuStream} = nothing)::Nothing
    removed_refs = lock(_TK_GEMM_LOCK) do
        for (k, ps) in _TK_GEMM_PTR_SCRATCH
            if (sid != UInt64(0) && k[2] == sid) ||
                    (stream !== nothing && ps.pinned_stream !== nothing && ps.pinned_stream.value === stream)
                ps.pinned_for_graph = false
                ps.pinned_stream = nothing
            end
        end
        foreach(p -> _unpin_shared_entry_stream_locked!(p, sid, stream), values(_TK_GEMM_CACHE))
        foreach(e -> _unpin_shared_entry_stream_locked!(e, sid, stream), values(_TK_GEMM_SCALAR_REFS))
        gr_out = nothing
        for (cid, (ctx, refs)) in collect(_GRAPH_PINNED_REFS)
            keep = Tuple{UInt64, Union{Nothing, WeakRef}, Any}[]
            for item in refs
                if _is_stream_entry_live_other(item[1], item[2], sid, stream)
                    push!(keep, item)
                elseif CUDA.CUDACore.isvalid(ctx)
                    gr_out === nothing && (gr_out = Tuple{CUDA.CuContext, Any}[])
                    push!(gr_out, (ctx, item[3]))
                end
            end
            if isempty(keep)
                delete!(_GRAPH_PINNED_REFS, cid)
            else
                _GRAPH_PINNED_REFS[cid] = (ctx, keep)
            end
        end
        gr_out
    end
    _sync_and_free_gemm_victims!(; graph_refs = removed_refs)
    return nothing
end

_unpin_gpu_gemm_stream_ext!(::Nothing)::Nothing = nothing
_unpin_gpu_gemm_stream_ext!(stream_id::Unsigned)::Nothing = _unpin_gemm_graph_stream!(UInt64(stream_id))
_unpin_gpu_gemm_stream_ext!(stream::CUDA.CuStream)::Nothing = _unpin_gemm_graph_stream!(_gemm_stream_id(stream), stream)
_unpin_gpu_gemm_stream_ext!(stream_id::Unsigned, stream::Union{Nothing, CUDA.CuStream})::Nothing =
    _unpin_gemm_graph_stream!(UInt64(stream_id), stream)

function _rebind_existing_cublas_stream!()::Nothing
    CUDA.functional() || return nothing
    tls = task_local_storage()
    haskey(tls, :CUBLAS) || return nothing
    states = tls[:CUBLAS]
    if !(states isa AbstractDict) || haskey(states, _cuda_ctx())
        CUDA.cuBLAS.handle()
    end
    return nothing
end

function _reclaim_gemm_cache!(include_pinned::Bool)::Nothing
    CUDA.functional() && _is_gemm_capturing() && return nothing
    if CUDA.functional() && lock(
            () -> !isempty(_TK_GEMM_CACHE) || !isempty(_TK_GEMM_PTR_SCRATCH) ||
                !isempty(_TK_GEMM_SCALAR_REFS) || !isempty(_GRAPH_PINNED_REFS) ||
                !isempty(_DEFERRED_GEMM_VICTIMS),
            _TK_GEMM_LOCK,
        )
        _rebind_existing_cublas_stream!()
    end
    _drain_retired_streams!()
    lock(_TK_STREAM_ID_LOCK) do
        filter!(p -> _is_stream_live(p.second[1]), _TK_STREAM_IDS)
    end
    plans_to_free, ptrs_to_free, scalars_to_free, graph_refs_to_free = lock(_TK_GEMM_LOCK) do
        dead_gr = _prune_dead_gemm_caches_locked!()
        p_out = _GemmPlan[]
        s_out = _GemmPtrScratch[]
        sc_out = _GemmScalarEntry[]
        gr_out = dead_gr === nothing ? Tuple{CUDA.CuContext, Any}[] : dead_gr
        if !isempty(_DEFERRED_GEMM_VICTIMS)
            keep_def = Any[]
            for v in _DEFERRED_GEMM_VICTIMS
                if _is_entry_busy(v)
                    push!(keep_def, v)
                elseif v isa _GemmPlan
                    push!(p_out, v)
                elseif v isa _GemmPtrScratch
                    push!(s_out, v)
                elseif v isa _GemmScalarEntry
                    push!(sc_out, v)
                elseif v isa Tuple{CUDA.CuContext, Any}
                    push!(gr_out, v)
                end
            end
            empty!(_DEFERRED_GEMM_VICTIMS)
            append!(_DEFERRED_GEMM_VICTIMS, keep_def)
        end
        for (k, p) in collect(_TK_GEMM_CACHE)
            if include_pinned
                delete!(_TK_GEMM_CACHE, k)
                _is_entry_busy(p) ? push!(_DEFERRED_GEMM_VICTIMS, p) : push!(p_out, p)
            elseif !_is_entry_pinned(p) && !_is_entry_busy(p)
                delete!(_TK_GEMM_CACHE, k)
                push!(p_out, p)
            end
        end
        for (k, ps) in collect(_TK_GEMM_PTR_SCRATCH)
            if include_pinned
                delete!(_TK_GEMM_PTR_SCRATCH, k)
                _is_entry_busy(ps) ? push!(_DEFERRED_GEMM_VICTIMS, ps) : push!(s_out, ps)
            elseif !_is_entry_pinned(ps) && !_is_entry_busy(ps)
                delete!(_TK_GEMM_PTR_SCRATCH, k)
                push!(s_out, ps)
            end
        end
        for (k, e) in collect(_TK_GEMM_SCALAR_REFS)
            if include_pinned || !_is_entry_pinned(e)
                delete!(_TK_GEMM_SCALAR_REFS, k)
                push!(sc_out, e)
                _is_common_gemm_scalar(k[3]) && delete!(_TK_GEMM_SCALAR_SEEDED, (k[1], k[2]))
            end
        end
        if include_pinned
            empty!(_TK_GEMM_SCALAR_SEEDED)
            for (_, (ctx, refs)) in _GRAPH_PINNED_REFS
                for (_, _, obj) in refs
                    push!(gr_out, (ctx, obj))
                end
            end
            empty!(_GRAPH_PINNED_REFS)
        end
        (p_out, s_out, sc_out, gr_out)
    end
    _sync_and_free_gemm_victims!(;
        plans = plans_to_free,
        ptrs = ptrs_to_free,
        scalars = scalars_to_free,
        graph_refs = graph_refs_to_free,
    )
    return nothing
end
