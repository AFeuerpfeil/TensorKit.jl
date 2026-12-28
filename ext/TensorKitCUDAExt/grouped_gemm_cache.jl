# -----------------------------------------------------------------------------
# Stream-Safe Cache, Scalar Table, Graph-Pinning & Reclaim for Grouped GEMM
# -----------------------------------------------------------------------------

const _GEMM_SMALL_MAX_DIM = 64
const _GEMM_TILE = 16
# Large-block shape groups (every block has `max(m, n, k) > _GEMM_SMALL_MAX_DIM`) with at most this many
# members are dispatched as direct per-block `cublasGemmEx` calls (`_GemmPlan.singles`), skipping the
# pointer-scratch patch kernel + `cublasGemmBatchedEx`; larger groups stay batched (`_GemmPlan.buckets`).
const _GEMM_DIRECT_MAX_COUNT = 2
const _GEMM_SUPPORTED_T = TensorKit.GemmSupportedEltype
const GemmBlockDesc = TensorKit.GemmBlockDesc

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

mutable struct _GemmPlan <: TensorKit.AbstractGemmPlan
    ctx::CUDA.CuContext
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
    _in_flight::Threads.Atomic{Int}
    owner_stream::Union{Nothing, WeakRef}
    multi_stream::Bool
end
function _GemmPlan(
        ctx, small_descs, small_tiles, zero_descs, zero_max_tiles,
        large_descs, buckets, singles, max_dim, pinned_for_graph, pinned_streams,
        last_used, in_flight::Integer,
    )
    return _GemmPlan(
        ctx, small_descs, small_tiles, zero_descs, zero_max_tiles,
        large_descs, buckets, singles, max_dim, pinned_for_graph, pinned_streams,
        UInt64(last_used), Threads.Atomic{Int}(Int(in_flight)), nothing, false,
    )
end

mutable struct _GemmPtrScratch
    ctx::CUDA.CuContext
    ptrA::CuVector{UInt64}
    ptrB::CuVector{UInt64}
    ptrC::CuVector{UInt64}
    pinned_for_graph::Bool
    pinned_stream::Union{Nothing, WeakRef}
    last_used::UInt64
    _in_flight::Threads.Atomic{Int}
    owner_stream::Union{Nothing, WeakRef}
end
function _GemmPtrScratch(
        ctx, ptrA, ptrB, ptrC, pinned_for_graph, pinned_stream, last_used, in_flight::Integer,
    )
    return _GemmPtrScratch(
        ctx, ptrA, ptrB, ptrC, pinned_for_graph, pinned_stream,
        UInt64(last_used), Threads.Atomic{Int}(Int(in_flight)), nothing,
    )
end

mutable struct _GemmScalarEntry
    ctx::CUDA.CuContext
    ref::Any
    pinned_for_graph::Bool
    pinned_streams::Union{Nothing, Vector{Tuple{UInt64, WeakRef}}}
    last_used::UInt64
end

# Remove `Base.getproperty` override on `_GemmPlan` / `_GemmPtrScratch`: use `_in_flight_count(e)`.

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

# O(1) LRU order metadata per cache dictionary (kept in sync on insert/touch/evict).
mutable struct _GemmLRUNode
    key::Any
    prev::Union{Nothing, _GemmLRUNode}
    next::Union{Nothing, _GemmLRUNode}
end
mutable struct _GemmLRUList
    nodes::IdDict{Any, _GemmLRUNode}
    head::Union{Nothing, _GemmLRUNode} # MRU
    tail::Union{Nothing, _GemmLRUNode} # LRU
    _GemmLRUList() = new(IdDict{Any, _GemmLRUNode}(), nothing, nothing)
end
const _TK_GEMM_PLAN_LRU = _GemmLRUList()
const _TK_GEMM_PTR_LRU = _GemmLRUList()
const _TK_GEMM_SCALAR_LRU = _GemmLRUList()

@inline function _gemm_lru_for(dict)
    dict === _TK_GEMM_CACHE && return _TK_GEMM_PLAN_LRU
    dict === _TK_GEMM_PTR_SCRATCH && return _TK_GEMM_PTR_LRU
    dict === _TK_GEMM_SCALAR_REFS && return _TK_GEMM_SCALAR_LRU
    return nothing
end
@inline function _lru_detach!(lru::_GemmLRUList, node::_GemmLRUNode)::Nothing
    p, n = node.prev, node.next
    if p === nothing
        lru.head = n
    else
        p.next = n
    end
    if n === nothing
        lru.tail = p
    else
        n.prev = p
    end
    node.prev = nothing
    node.next = nothing
    return nothing
end
@inline function _lru_push_front!(lru::_GemmLRUList, node::_GemmLRUNode)::Nothing
    h = lru.head
    node.prev = nothing
    node.next = h
    if h === nothing
        lru.tail = node
    else
        h.prev = node
    end
    lru.head = node
    return nothing
end
@inline function _lru_touch_locked!(lru::_GemmLRUList, key, entry)::Nothing
    node = get(lru.nodes, entry, nothing)
    if node === nothing
        node = _GemmLRUNode(key, nothing, nothing)
        lru.nodes[entry] = node
        _lru_push_front!(lru, node)
    elseif node !== lru.head
        node.key = key
        _lru_detach!(lru, node)
        _lru_push_front!(lru, node)
    end
    return nothing
end
@inline function _lru_remove_locked!(lru::_GemmLRUList, entry)::Nothing
    node = pop!(lru.nodes, entry, nothing)
    node === nothing || _lru_detach!(lru, node)
    return nothing
end
@inline function _lru_empty_locked!(lru::_GemmLRUList)::Nothing
    empty!(lru.nodes)
    lru.head = nothing
    lru.tail = nothing
    return nothing
end

# Track whether a plan has only been used on a single stream so eviction can use
# `CUDA.synchronize(stream)` instead of `CUDA.device_synchronize()`.
# NOTE: If the previous owner stream `WeakRef` has been GC'd or invalidated,
# `cuStreamDestroy` may have returned while queued kernels are still running —
# conservatively escalate to `multi_stream = true` so eviction performs a full
# context sync before freeing cached device buffers.
@inline function _record_plan_stream_locked!(p::_GemmPlan, st::CUDA.CuStream)::Nothing
    p.multi_stream && return nothing
    os = p.owner_stream
    if os === nothing
        p.owner_stream = WeakRef(st)
    else
        prev = os.value
        if prev === nothing || (prev isa CUDA.CuStream && !_cu_stream_isvalid(prev))
            p.multi_stream = true
            p.owner_stream = nothing
        elseif prev !== st
            p.multi_stream = true
            p.owner_stream = nothing
        end
    end
    return nothing
end

# Per-thread (ctx, stream) ID cache validated by current Task to avoid both SpinLock/driver
# overhead on hot paths AND `task_local_storage()` IdDict allocation for short-lived tasks
# (e.g. OhMyThreads chunks). Falls back to allocating a fresh struct when accessed from a
# different thread or when `threadid()` exceeds the preallocated table.
mutable struct _TaskCtxStreamCache
    task::Union{Nothing, Task}
    ctx_ref::WeakRef
    cid::UInt
    st_ref::WeakRef
    sid::UInt64
    _TaskCtxStreamCache() = new(nothing, WeakRef(nothing), UInt(0), WeakRef(nothing), UInt64(0))
end
const _MAX_THREAD_CTX_STREAM_SLOTS = max(Threads.maxthreadid(), 256)
const _THREAD_CTX_STREAM_CACHE = [_TaskCtxStreamCache() for _ in 1:_MAX_THREAD_CTX_STREAM_SLOTS]

@inline function _get_tls_ctx_stream()::_TaskCtxStreamCache
    tid = Threads.threadid()
    t = current_task()
    if 1 <= tid <= length(_THREAD_CTX_STREAM_CACHE)
        @inbounds c = _THREAD_CTX_STREAM_CACHE[tid]
        if c.task !== t
            c.task = t
            c.ctx_ref = WeakRef(nothing)
            c.cid = UInt(0)
            c.st_ref = WeakRef(nothing)
            c.sid = UInt64(0)
        end
        return c
    end
    c = _TaskCtxStreamCache()
    c.task = t
    return c
end

# Context/stream/scalar helpers below implement `TensorKit`'s CUDA adapter API
# (with `_`-prefixed aliases preserved for internal & compatibility callers).
@inline function _cuda_ctx()
    return isdefined(CUDA, :context) ? CUDA.context() : CUDA.current_context()
end
@inline function TensorKit.gemm_ctx_id(ctx::CUDA.CuContext)::UInt
    c = _get_tls_ctx_stream()
    if c.cid != UInt(0) && c.ctx_ref.value === ctx
        return c.cid
    end
    cid = UInt(Base.unsafe_convert(_CUcontext, ctx))
    if cid != UInt(0)
        c.ctx_ref = WeakRef(ctx)
        c.cid = cid
    end
    return cid
end
const _gemm_ctx_id = TensorKit.gemm_ctx_id
@inline _cuda_ctx_id()::UInt = TensorKit.gemm_ctx_id(_cuda_ctx())
@inline TensorKit.cuda_ctx_isvalid(ctx::CUDA.CuContext)::Bool = _cu_ctx_isvalid(ctx)
const _cuda_ctx_isvalid = TensorKit.cuda_ctx_isvalid
@inline TensorKit.is_gemm_capturing(st::CUDA.CuStream)::Bool = CUDA.is_capturing(st)
@inline _is_gemm_capturing()::Bool = CUDA.is_capturing()

function TensorKit.gemm_stream_id(st::CUDA.CuStream)::UInt64
    tls_c = _get_tls_ctx_stream()
    if tls_c.sid != UInt64(0) && tls_c.st_ref.value === st
        return tls_c.sid
    end
    oid = objectid(st)
    cached = lock(_TK_STREAM_ID_LOCK) do
        entry = get(_TK_STREAM_IDS, oid, nothing)
        (entry !== nothing && entry[1].value === st) ? entry[2] : UInt64(0)
    end
    if cached != UInt64(0)
        tls_c.st_ref = WeakRef(st)
        tls_c.sid = cached
        return cached
    end
    _cu_stream_isvalid(st) || return UInt64(0)
    # Never invoke cuStreamGetId during active capture (it invalidates CUDA stream capture).
    CUDA.is_capturing(st) && return UInt64(0)
    uid = _cu_stream_unique_id(st)
    uid == UInt64(0) && return UInt64(0)
    lock(_TK_STREAM_ID_LOCK) do
        if length(_TK_STREAM_IDS) > 64
            filter!(p -> TensorKit.is_stream_live(p.second[1]), _TK_STREAM_IDS)
        end
        _TK_STREAM_IDS[oid] = (WeakRef(st), uid)
    end
    tls_c.st_ref = WeakRef(st)
    tls_c.sid = uid
    return uid
end
@inline _gemm_stream_id(st::CUDA.CuStream = CUDA.stream())::UInt64 = TensorKit.gemm_stream_id(st)
@inline _cuda_stream_id()::UInt = UInt(_gemm_stream_id())

const _gemm_scalar = TensorKit.gemm_scalar
@inline _norm_gemm_scalar(val::T) where {T <: _GEMM_SUPPORTED_T} = val + zero(T)
@inline TensorKit.gemm_device_id(data::CuArray)::Int = Int(CUDA.deviceid(CUDA.device(data)))
const _gemm_device_id = TensorKit.gemm_device_id
@inline TensorKit.with_gemm_dev(f::F, dev::CUDA.CuDevice) where {F} =
    CUDA.device() == dev ? f() : CUDA.device!(f, dev)
@inline TensorKit.with_gemm_dev(f::F, data::CuArray) where {F} =
    TensorKit.with_gemm_dev(f, CUDA.device(data))
@inline _with_gemm_dev(f::F, did::Int) where {F} =
    Int(CUDA.deviceid(CUDA.device())) == did ? f() : CUDA.device!(f, did)
@inline _gemm_compute_type(::Type{T}) where {T <: Union{Float32, ComplexF32}} = CUDA.cuBLAS.CUBLAS_COMPUTE_32F
@inline _gemm_compute_type(::Type{T}) where {T <: Union{Float64, ComplexF64}} = CUDA.cuBLAS.CUBLAS_COMPUTE_64F
@inline _is_common_gemm_scalar(v) = iszero(v) || v == one(v) || v == convert(typeof(v), -1)

@inline TensorKit.raw_cu_ptr(a::CuArray{T}) where {T} = _cu_raw_ptr(a)
@inline TensorKit.raw_cu_ptr(r::_CuRefValue{T}) where {T} = _cu_raw_ptr(r)
const _raw_cu_ptr = TensorKit.raw_cu_ptr

@inline function _drain_retired_streams!()::Nothing
    CUDA.functional() && !_is_gemm_capturing() && _cu_drain_retired!()
    return nothing
end

@inline TensorKit.is_stream_live(wr::WeakRef)::Bool =
    (s = wr.value) isa CUDA.CuStream && _cu_stream_isvalid(s)
const _is_stream_live = TensorKit.is_stream_live
const _is_stream_entry_live_other = TensorKit.is_stream_entry_live_other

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

@inline function TensorKit.gemm_in_flight_count(e::Union{_GemmPlan, _GemmPtrScratch})::Int
    return getfield(e, :_in_flight)[]
end
@inline function _in_flight_count(e::Union{_GemmPlan, _GemmPtrScratch})::Int
    return TensorKit.gemm_in_flight_count(e)
end
@inline _is_entry_busy(e::Union{_GemmPlan, _GemmPtrScratch})::Bool = _in_flight_count(e) > 0
@inline _is_entry_busy(::Any)::Bool = false

@inline function _atomic_inc_in_flight!(e::Union{_GemmPlan, _GemmPtrScratch})::Nothing
    Threads.atomic_add!(getfield(e, :_in_flight), 1)
    return nothing
end

@inline function _atomic_dec_in_flight!(e::Union{_GemmPlan, _GemmPtrScratch})::Nothing
    af = getfield(e, :_in_flight)
    while true
        cur = af[]
        cur <= 0 && return nothing
        Threads.atomic_cas!(af, cur, cur - 1) === cur && return nothing
    end
end

@inline _acquire_gemm_plan!(p::_GemmPlan)::Nothing = _atomic_inc_in_flight!(p)
@inline TensorKit.release_gemm_plan!(p::_GemmPlan)::Nothing = _atomic_dec_in_flight!(p)
const _release_gemm_plan! = TensorKit.release_gemm_plan!
@inline _acquire_ptr_scratch!(ps::_GemmPtrScratch)::Nothing = _atomic_inc_in_flight!(ps)
@inline TensorKit.release_ptr_scratch!(ps::_GemmPtrScratch)::Nothing = _atomic_dec_in_flight!(ps)
const _release_ptr_scratch! = TensorKit.release_ptr_scratch!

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
                _cu_ctx_isvalid(entry[1]) && _cu_stream_isvalid(entry[2])
            return entry[2]
        end
        filter!(p -> _cu_ctx_isvalid(p.second[1]) && _cu_stream_isvalid(p.second[2]), _TK_ALLOC_STREAMS)
        s = _cuda_ctx() == ctx ?
            CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING) :
            CUDA.context!(() -> CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING), ctx)
        _TK_ALLOC_STREAMS[cid] = (ctx, s)
        return s
    end
end

function TensorKit.alloc_on_helper_stream(f::F, ctx::CUDA.CuContext) where {F}
    hs = _get_alloc_stream(ctx)
    res = CUDA.stream() == hs ? f() : CUDA.stream!(f, hs)
    CUDA.synchronize(hs)
    return res
end
@inline _alloc_on_helper_stream(f::F, ctx::CUDA.CuContext = _cuda_ctx()) where {F} =
    TensorKit.alloc_on_helper_stream(f, ctx)

@inline function TensorKit.upload_uncached(::Type{<:CuVector}, vec::AbstractVector{X})::CuVector{X} where {X}
    cu = CuVector{X}(undef, length(vec))
    isempty(vec) || copyto!(cu, vec)
    return cu
end
@inline _upload_uncached(vec::AbstractVector) = TensorKit.upload_uncached(CuVector, vec)

function _pin_graph_ref_locked!(ctx::CUDA.CuContext, sid::UInt64, wr::Union{Nothing, WeakRef}, obj)::Nothing
    slot = get!(() -> (ctx, Tuple{UInt64, Union{Nothing, WeakRef}, Any}[]), _GRAPH_PINNED_REFS, _gemm_ctx_id(ctx))
    push!(slot[2], (sid, wr, obj))
    return nothing
end

function TensorKit.ensure_gemm_scalars_seeded!(ctx::CUDA.CuContext, ::Type{T})::Nothing where {T <: _GEMM_SUPPORTED_T}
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
            if existing === nothing || !_cu_ctx_isvalid(existing.ctx)
                existing === nothing || _lru_remove_locked!(_TK_GEMM_SCALAR_LRU, existing)
                se = _GemmScalarEntry(ctx, refs[i], false, nothing, _next_gemm_tick_locked!())
                _TK_GEMM_SCALAR_REFS[k] = se
                _lru_touch_locked!(_TK_GEMM_SCALAR_LRU, k, se)
            end
        end
        push!(_TK_GEMM_SCALAR_SEEDED, (cid, T))
        (_trim_gemm_scalars_locked!(_TK_GEMM_SCALAR_CAP), dgr)
    end
    _sync_and_free_gemm_victims!(; scalars = victims, graph_refs = dead_gr)
    return nothing
end
const _ensure_gemm_scalars_seeded! = TensorKit.ensure_gemm_scalars_seeded!

function TensorKit.gemm_scalar_ref(ctx::CUDA.CuContext, ::Type{T}, val::T) where {T <: _GEMM_SUPPORTED_T}
    cid = _gemm_ctx_id(ctx)
    vnorm = _norm_gemm_scalar(val)
    key = (cid, T, vnorm)
    st = CUDA.stream()
    capturing = _is_gemm_capturing()
    sid = _gemm_stream_id(st)
    hit = lock(_TK_GEMM_LOCK) do
        e = get(_TK_GEMM_SCALAR_REFS, key, nothing)
        if e !== nothing && _cu_ctx_isvalid(e.ctx)
            e.last_used = _next_gemm_tick_locked!()
            _lru_touch_locked!(_TK_GEMM_SCALAR_LRU, key, e)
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
        if e !== nothing && _cu_ctx_isvalid(e.ctx)
            e.last_used = _next_gemm_tick_locked!()
            _lru_touch_locked!(_TK_GEMM_SCALAR_LRU, key, e)
            return e.ref
        end
        return nothing
    end
    hit2 !== nothing && return hit2
    ref = _alloc_on_helper_stream(() -> CUDA.CuRef{T}(vnorm), ctx)
    res, victims, dead_gr = lock(_TK_GEMM_LOCK) do
        dgr = _prune_dead_gemm_caches_locked!()
        existing = get(_TK_GEMM_SCALAR_REFS, key, nothing)
        if existing !== nothing && _cu_ctx_isvalid(existing.ctx)
            existing.last_used = _next_gemm_tick_locked!()
            _lru_touch_locked!(_TK_GEMM_SCALAR_LRU, key, existing)
            return (existing.ref, nothing, dgr)
        end
        ev = _trim_gemm_scalars_locked!(_TK_GEMM_SCALAR_CAP - 1)
        existing === nothing || _lru_remove_locked!(_TK_GEMM_SCALAR_LRU, existing)
        se = _GemmScalarEntry(ctx, ref, false, nothing, _next_gemm_tick_locked!())
        _TK_GEMM_SCALAR_REFS[key] = se
        _lru_touch_locked!(_TK_GEMM_SCALAR_LRU, key, se)
        return (ref, ev, dgr)
    end
    _sync_and_free_gemm_victims!(; scalars = victims, graph_refs = dead_gr)
    return res
end
@inline TensorKit.gemm_scalar_ref(ctx::CUDA.CuContext, ::Type{T}, val) where {T <: _GEMM_SUPPORTED_T} =
    TensorKit.gemm_scalar_ref(ctx, T, _gemm_scalar(T, val))
const _gemm_scalar_ref = TensorKit.gemm_scalar_ref

function TensorKit.get_ptr_scratch(ctx::CUDA.CuContext, nl::Int; lease::Bool = false)::_GemmPtrScratch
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
        if ps !== nothing && _cu_ctx_isvalid(ps.ctx) && length(ps.ptrA) >= nl
            ps.last_used = _next_gemm_tick_locked!()
            ps.owner_stream = WeakRef(st)
            _lru_touch_locked!(_TK_GEMM_PTR_LRU, key, ps)
            if capturing
                ps.pinned_for_graph = true
                ps.pinned_stream = WeakRef(st)
            elseif ps.pinned_stream !== nothing && !_is_stream_live(ps.pinned_stream)
                ps.pinned_for_graph = false
                ps.pinned_stream = nothing
            end
            lease && _atomic_inc_in_flight!(ps)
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
        if existing !== nothing && _cu_ctx_isvalid(existing.ctx)
            if length(existing.ptrA) >= nl
                existing.last_used = _next_gemm_tick_locked!()
                existing.owner_stream = WeakRef(st)
                _lru_touch_locked!(_TK_GEMM_PTR_LRU, key, existing)
                lease && _atomic_inc_in_flight!(existing)
                return (existing, nothing, nothing, fresh, dgr)
            end
            _lru_remove_locked!(_TK_GEMM_PTR_LRU, existing)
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
        fresh.owner_stream = WeakRef(st)
        lease && _atomic_inc_in_flight!(fresh)
        _TK_GEMM_PTR_SCRATCH[key] = fresh
        _lru_touch_locked!(_TK_GEMM_PTR_LRU, key, fresh)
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
const _get_ptr_scratch = TensorKit.get_ptr_scratch

function TensorKit.lookup_gemm_plan(
        key,
        st::CUDA.CuStream,
        capturing::Bool = _is_gemm_capturing(),
        sid::UInt64 = _gemm_stream_id(st);
        lease::Bool = false,
    )::Union{Nothing, _GemmPlan}
    return lock(_TK_GEMM_LOCK) do
        p = get(_TK_GEMM_CACHE, key, nothing)
        if p !== nothing && _cu_ctx_isvalid(p.ctx)
            p.last_used = _next_gemm_tick_locked!()
            _record_plan_stream_locked!(p, st)
            _lru_touch_locked!(_TK_GEMM_PLAN_LRU, key, p)
            capturing && _pin_shared_entry_locked!(p, st, sid)
            lease && _atomic_inc_in_flight!(p)
            return p
        end
        return nothing
    end
end
@inline function _lookup_gemm_plan(
        key,
        st::CUDA.CuStream = CUDA.stream(),
        capturing::Bool = _is_gemm_capturing(),
        sid::UInt64 = _gemm_stream_id(st);
        lease::Bool = false,
    )::Union{Nothing, _GemmPlan}
    return TensorKit.lookup_gemm_plan(key, st, capturing, sid; lease)
end

function TensorKit.cache_gemm_plan!(key, plan::_GemmPlan; lease::Bool = false)::_GemmPlan
    st = CUDA.functional() ? CUDA.stream() : nothing
    res, evicted, discard, dead_gr = lock(_TK_GEMM_LOCK) do
        dgr = _prune_dead_gemm_caches_locked!()
        existing = get(_TK_GEMM_CACHE, key, nothing)
        if existing !== nothing && _cu_ctx_isvalid(existing.ctx)
            existing.last_used = _next_gemm_tick_locked!()
            st === nothing || _record_plan_stream_locked!(existing, st)
            _lru_touch_locked!(_TK_GEMM_PLAN_LRU, key, existing)
            lease && _atomic_inc_in_flight!(existing)
            return (existing, nothing, plan, dgr)
        end
        existing === nothing || _lru_remove_locked!(_TK_GEMM_PLAN_LRU, existing)
        ev = _evict_unpinned_to_cap_locked!(_TK_GEMM_CACHE, _TK_GEMM_CACHE_CAP - 1, _GemmPlan)
        plan.last_used = _next_gemm_tick_locked!()
        st === nothing || _record_plan_stream_locked!(plan, st)
        lease && _atomic_inc_in_flight!(plan)
        _TK_GEMM_CACHE[key] = plan
        _lru_touch_locked!(_TK_GEMM_PLAN_LRU, key, plan)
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
const _cache_gemm_plan! = TensorKit.cache_gemm_plan!

# -----------------------------------------------------------------------------
# Stream-Safe Synchronization, Eviction & Reclaim for Grouped GEMM Caches
# -----------------------------------------------------------------------------

function TensorKit.with_valid_ctx(f::F, ctx::CUDA.CuContext) where {F}
    _cu_ctx_isvalid(ctx) || return nothing
    _cuda_ctx() == ctx && return f()
    return CUDA.context!(f, ctx)
end
const _with_valid_ctx = TensorKit.with_valid_ctx

function TensorKit.collect_valid_ctxs!(ctxs::Vector{CUDA.CuContext}, entries)::Nothing
    for e in entries
        ctx = e.ctx
        if _cu_ctx_isvalid(ctx) && !any(c -> c == ctx, ctxs)
            push!(ctxs, ctx)
        end
    end
    return nothing
end
const _collect_valid_ctxs! = TensorKit.collect_valid_ctxs!

function TensorKit.sync_context!(ctx::CUDA.CuContext)::Bool
    (CUDA.functional() && _cu_ctx_isvalid(ctx)) || return false
    res = _with_valid_ctx(ctx) do
        CUDA.is_capturing() && return false
        CUDA.device_synchronize()
        return true
    end
    return res === true
end
const _sync_context! = TensorKit.sync_context!

function _safe_unsafe_free!(v)::Nothing
    v === nothing && return nothing
    try
        CUDA.unsafe_free!(v)
    catch e
        e isa CUDA.CuError || rethrow()
    end
    return nothing
end
@inline TensorKit.safe_unsafe_free!(v::CUDA.AnyCuArray)::Nothing = _safe_unsafe_free!(v)
@inline function TensorKit.safe_unsafe_free!(v::_CuRefValue)::Nothing
    return _cu_unsafe_free_ref!(v)
end
@inline _safe_unsafe_free!(v::_CuRefValue)::Nothing = _cu_unsafe_free_ref!(v)

function TensorKit.free_gemm_plan!(p::_GemmPlan)::Nothing
    _with_valid_ctx(p.ctx) do
        foreach(_safe_unsafe_free!, (p.small_descs, p.small_tiles, p.zero_descs, p.large_descs))
    end
    return nothing
end
const _free_gemm_plan! = TensorKit.free_gemm_plan!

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
                _cu_ctx_isvalid(p.ctx) && push!(_DEFERRED_GEMM_VICTIMS, p)
            end
        end
        if ptrs !== nothing
            for ps in ptrs
                _cu_ctx_isvalid(ps.ctx) && push!(_DEFERRED_GEMM_VICTIMS, ps)
            end
        end
        if scalars !== nothing
            for sc in scalars
                _cu_ctx_isvalid(sc.ctx) && push!(_DEFERRED_GEMM_VICTIMS, sc)
            end
        end
        if graph_refs !== nothing
            for gr in graph_refs
                _cu_ctx_isvalid(gr[1]) && push!(_DEFERRED_GEMM_VICTIMS, gr)
            end
        end
    end
    return nothing
end

function _sync_stream!(ctx::CUDA.CuContext, st::CUDA.CuStream)::Bool
    (CUDA.functional() && _cu_ctx_isvalid(ctx)) || return false
    # `cuStreamDestroy` can return while queued kernels are still running, so an
    # invalid/destroyed stream must fall back to a full context sync rather than
    # being treated as already finished.
    _cu_stream_isvalid(st) || return _sync_context!(ctx)
    res = _with_valid_ctx(ctx) do
        CUDA.is_capturing(st) && return false
        CUDA.synchronize(st)
        return true
    end
    return res === true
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
    # Prefer stream-scoped sync for single-stream plans and ptr scratch entries;
    # fall back to context-wide sync for multi-stream plans, dead/GC'd/invalid owner
    # streams (`cuStreamDestroy` may return while kernels are still running), scalars,
    # or graph refs.
    full_ctxs = CUDA.CuContext[]
    streams_to_sync = Tuple{CUDA.CuContext, CUDA.CuStream}[]
    @inline function _add_full_ctx!(ctx::CUDA.CuContext)
        if _cu_ctx_isvalid(ctx) && !any(c -> c == ctx, full_ctxs)
            push!(full_ctxs, ctx)
        end
    end
    @inline function _add_stream!(ctx::CUDA.CuContext, st::CUDA.CuStream)
        if _cu_ctx_isvalid(ctx) && _cu_stream_isvalid(st) &&
                !any(p -> p[1] == ctx && p[2] === st, streams_to_sync)
            push!(streams_to_sync, (ctx, st))
        end
    end
    if has_p
        for p in plans
            _cu_ctx_isvalid(p.ctx) || continue
            if !p.multi_stream && p.owner_stream !== nothing
                st = p.owner_stream.value
                if st isa CUDA.CuStream && _cu_stream_isvalid(st)
                    _add_stream!(p.ctx, st)
                else
                    # Dead/GC'd or destroyed stream: kernels may still be running.
                    _add_full_ctx!(p.ctx)
                end
            elseif p.multi_stream
                _add_full_ctx!(p.ctx)
            end
            # Never-executed plan (`!multi_stream && owner_stream === nothing`) needs no sync.
        end
    end
    if has_s
        for ps in ptrs
            _cu_ctx_isvalid(ps.ctx) || continue
            if ps.owner_stream !== nothing
                st = ps.owner_stream.value
                if st isa CUDA.CuStream && _cu_stream_isvalid(st)
                    _add_stream!(ps.ctx, st)
                else
                    # Dead/GC'd or destroyed stream: kernels may still be running.
                    _add_full_ctx!(ps.ctx)
                end
            else
                _add_full_ctx!(ps.ctx)
            end
        end
    end
    has_sc && _collect_valid_ctxs!(full_ctxs, scalars)
    if has_gr
        for (ctx, _) in graph_refs
            _add_full_ctx!(ctx)
        end
    end
    synced_ctxs = CUDA.CuContext[]
    synced_streams = Tuple{CUDA.CuContext, CUDA.CuStream}[]
    GC.@preserve plans ptrs scalars graph_refs begin
        for ctx in full_ctxs
            _sync_context!(ctx) && push!(synced_ctxs, ctx)
        end
        for (ctx, st) in streams_to_sync
            any(c -> c == ctx, synced_ctxs) && continue
            _sync_stream!(ctx, st) && push!(synced_streams, (ctx, st))
        end
    end
    @inline function _is_plan_synced(p::_GemmPlan)::Bool
        any(c -> c == p.ctx, synced_ctxs) && return true
        p.multi_stream && return false
        os = p.owner_stream
        os === nothing && return true
        st = os.value
        (st isa CUDA.CuStream && _cu_stream_isvalid(st)) || return false
        return any(q -> q[1] == p.ctx && q[2] === st, synced_streams)
    end
    @inline function _is_ptr_synced(ps::_GemmPtrScratch)::Bool
        any(c -> c == ps.ctx, synced_ctxs) && return true
        os = ps.owner_stream
        os === nothing && return false
        st = os.value
        (st isa CUDA.CuStream && _cu_stream_isvalid(st)) || return false
        return any(q -> q[1] == ps.ctx && q[2] === st, synced_streams)
    end
    free_p = has_p ? _GemmPlan[] : nothing
    free_s = has_s ? _GemmPtrScratch[] : nothing
    free_gr = has_gr ? Tuple{CUDA.CuContext, Any}[] : nothing
    lock(_TK_GEMM_LOCK) do
        if has_p
            for p in plans
                _cu_ctx_isvalid(p.ctx) || continue
                if _is_plan_synced(p) && !_is_entry_busy(p)
                    push!(free_p, p)
                else
                    push!(_DEFERRED_GEMM_VICTIMS, p)
                end
            end
        end
        if has_s
            for ps in ptrs
                _cu_ctx_isvalid(ps.ctx) || continue
                if _is_ptr_synced(ps) && !_is_entry_busy(ps)
                    push!(free_s, ps)
                else
                    push!(_DEFERRED_GEMM_VICTIMS, ps)
                end
            end
        end
        if has_sc
            for sc in scalars
                _cu_ctx_isvalid(sc.ctx) || continue
                any(c -> c == sc.ctx, synced_ctxs) || push!(_DEFERRED_GEMM_VICTIMS, sc)
            end
        end
        if has_gr
            for gr in graph_refs
                _cu_ctx_isvalid(gr[1]) || continue
                if any(c -> c == gr[1], synced_ctxs)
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
    for (k, p) in collect(_TK_GEMM_CACHE)
        if !_cu_ctx_isvalid(p.ctx)
            delete!(_TK_GEMM_CACHE, k)
            _lru_remove_locked!(_TK_GEMM_PLAN_LRU, p)
        end
    end
    for (k, ps) in collect(_TK_GEMM_PTR_SCRATCH)
        if !_cu_ctx_isvalid(ps.ctx)
            delete!(_TK_GEMM_PTR_SCRATCH, k)
            _lru_remove_locked!(_TK_GEMM_PTR_LRU, ps)
        end
    end
    dead_cids = nothing
    for (k, e) in collect(_TK_GEMM_SCALAR_REFS)
        if !_cu_ctx_isvalid(e.ctx)
            delete!(_TK_GEMM_SCALAR_REFS, k)
            _lru_remove_locked!(_TK_GEMM_SCALAR_LRU, e)
            dead_cids === nothing && (dead_cids = Set{UInt}())
            push!(dead_cids, k[1])
        end
    end
    dead_cids === nothing || filter!(st -> !(st[1] in dead_cids), _TK_GEMM_SCALAR_SEEDED)
    dead_graph_refs = nothing
    capturing = CUDA.functional() && _is_gemm_capturing()
    for (cid, (ctx, refs)) in collect(_GRAPH_PINNED_REFS)
        if !_cu_ctx_isvalid(ctx)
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
    filter!(v -> _cu_ctx_isvalid(_victim_ctx(v)), _DEFERRED_GEMM_VICTIMS)
    return dead_graph_refs
end

function _find_unpinned_key(dict::Dict; skip_common::Bool = false)
    lru = _gemm_lru_for(dict)
    if lru !== nothing && length(lru.nodes) == length(dict)
        # Walk from LRU tail; O(1) when tail is unpinned and idle.
        # Verify monotonicity of `last_used` against neighbor in case a caller (e.g. a test)
        # directly mutated `entry.last_used` without going through `_lru_touch_locked!`.
        node = lru.tail
        in_order = true
        prev_t = UInt64(0)
        while node !== nothing
            k = node.key
            v = get(dict, k, nothing)
            if v === nothing
                in_order = false
                break
            end
            if v.last_used < prev_t
                in_order = false
                break
            end
            prev_t = v.last_used
            if !_is_entry_pinned(v) && !_is_entry_busy(v) && (!skip_common || !_is_common_gemm_scalar(k[3]))
                # Check if the preceding (newer) node has a strictly smaller `last_used` (manual bump).
                pn = node.prev
                if pn !== nothing
                    pv = get(dict, pn.key, nothing)
                    if pv === nothing || pv.last_used < v.last_used
                        in_order = false
                        break
                    end
                end
                return k
            end
            node = node.prev
        end
        in_order && return nothing
    end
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
    lru = _gemm_lru_for(dict)
    victims = nothing
    while length(dict) > target
        victim = _find_unpinned_key(dict)
        victim === nothing && break
        victims === nothing && (victims = V[])
        val = pop!(dict, victim)
        lru === nothing || _lru_remove_locked!(lru, val)
        push!(victims, val)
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
        val = pop!(_TK_GEMM_SCALAR_REFS, victim)
        _lru_remove_locked!(_TK_GEMM_SCALAR_LRU, val)
        push!(victims, val)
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
                elseif _cu_ctx_isvalid(ctx)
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
                _lru_remove_locked!(_TK_GEMM_PLAN_LRU, p)
                _is_entry_busy(p) ? push!(_DEFERRED_GEMM_VICTIMS, p) : push!(p_out, p)
            elseif !_is_entry_pinned(p) && !_is_entry_busy(p)
                delete!(_TK_GEMM_CACHE, k)
                _lru_remove_locked!(_TK_GEMM_PLAN_LRU, p)
                push!(p_out, p)
            end
        end
        for (k, ps) in collect(_TK_GEMM_PTR_SCRATCH)
            if include_pinned
                delete!(_TK_GEMM_PTR_SCRATCH, k)
                _lru_remove_locked!(_TK_GEMM_PTR_LRU, ps)
                _is_entry_busy(ps) ? push!(_DEFERRED_GEMM_VICTIMS, ps) : push!(s_out, ps)
            elseif !_is_entry_pinned(ps) && !_is_entry_busy(ps)
                delete!(_TK_GEMM_PTR_SCRATCH, k)
                _lru_remove_locked!(_TK_GEMM_PTR_LRU, ps)
                push!(s_out, ps)
            end
        end
        for (k, e) in collect(_TK_GEMM_SCALAR_REFS)
            if include_pinned || !_is_entry_pinned(e)
                delete!(_TK_GEMM_SCALAR_REFS, k)
                _lru_remove_locked!(_TK_GEMM_SCALAR_LRU, e)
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

@inline _cu_vec_bytes(v)::Int = v === nothing ? 0 : sizeof(v)
@inline function _cu_ref_bytes(r)::Int
    r isa _CuRefValue && return sizeof(eltype(r))
    return 0
end
function _gemm_plan_bytes(p::_GemmPlan)::Int
    return _cu_vec_bytes(p.small_descs) + _cu_vec_bytes(p.small_tiles) +
        _cu_vec_bytes(p.zero_descs) + _cu_vec_bytes(p.large_descs)
end
function _gemm_ptr_bytes(ps::_GemmPtrScratch)::Int
    return _cu_vec_bytes(ps.ptrA) + _cu_vec_bytes(ps.ptrB) + _cu_vec_bytes(ps.ptrC)
end
function _gemm_graph_ref_bytes(obj)::Int
    if obj isa Tuple
        return sum(_cu_vec_bytes, obj; init = 0)
    elseif obj isa CuArray
        return sizeof(obj)
    end
    return _cu_ref_bytes(obj)
end

function _gemm_cache_bytes()::Int
    return lock(_TK_GEMM_LOCK) do
        total = 0
        for p in values(_TK_GEMM_CACHE)
            total += _gemm_plan_bytes(p)
        end
        for ps in values(_TK_GEMM_PTR_SCRATCH)
            total += _gemm_ptr_bytes(ps)
        end
        for e in values(_TK_GEMM_SCALAR_REFS)
            total += _cu_ref_bytes(e.ref)
        end
        for (_, (_, refs)) in _GRAPH_PINNED_REFS
            for (_, _, obj) in refs
                total += _gemm_graph_ref_bytes(obj)
            end
        end
        for v in _DEFERRED_GEMM_VICTIMS
            if v isa _GemmPlan
                total += _gemm_plan_bytes(v)
            elseif v isa _GemmPtrScratch
                total += _gemm_ptr_bytes(v)
            elseif v isa _GemmScalarEntry
                total += _cu_ref_bytes(v.ref)
            elseif v isa Tuple{CUDA.CuContext, Any}
                total += _gemm_graph_ref_bytes(v[2])
            end
        end
        total
    end
end
