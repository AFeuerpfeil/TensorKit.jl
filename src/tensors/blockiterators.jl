"""
    abstract type AbstractBlockIterator

Supertype of the iterators returned by [`blocks`](@ref), over `sector => block` pairs.

Next to iteration, the blocks can be looked up by sector, with the token interface of
Dictionaries.jl: `gettoken(iter, c)` returns whether there is a block for `c`, together with a token
from which `gettokenvalue(iter, token)` retrieves that block without looking up `c` again.
Subtypes implement `iterate`, `length`, `eltype`, `gettoken` and `gettokenvalue`; `iter[c]` and
`hasblock(iter, c)` then follow.

Unlike [`block(t, c)`](@ref), which returns an empty block of the right size, `iter[c]` throws a
`KeyError` if there is no block for `c`.
"""
abstract type AbstractBlockIterator end

Base.IteratorSize(::AbstractBlockIterator) = Base.HasLength()
Base.IteratorEltype(::AbstractBlockIterator) = Base.HasEltype()
hasblock(iter::AbstractBlockIterator, c::Sector) = first(gettoken(iter, c))
function Base.getindex(iter::AbstractBlockIterator, c::Sector)
    found, token = gettoken(iter, c)
    found || throw(KeyError(c))
    return gettokenvalue(iter, token)
end

"""
    struct BlockIterator{T,S} <: AbstractBlockIterator

Iterate over `sector => block` pairs.

By default, `t` is a tensor and `structure` lists its sectors. A `TensorMap` stores only
its data vector and block layout here, so tensors of different ranks can share the same
iterator type.
"""
struct BlockIterator{T, S} <: AbstractBlockIterator
    t::T
    structure::S
end

Base.eltype(::Type{<:BlockIterator{T}}) where {T} = Pair{sectortype(T), blocktype(T)}
Base.length(iter::BlockIterator) = length(iter.structure)
Base.isdone(iter::BlockIterator, state...) = Base.isdone(iter.structure, state...)

# default: the tensor and its block sectors
function Base.iterate(iter::BlockIterator{<:AbstractTensorMap}, state...)
    next = iterate(iter.structure, state...)
    isnothing(next) && return next
    c, newstate = next
    return c => block(iter.t, c), newstate
end

# Block iterators without tokens of their own use the sector as token, following the fallback of
# Dictionaries.jl for containers that are not tokenizable.
Dictionaries.istokenizable(::BlockIterator) = false
Dictionaries.tokentype(iter::BlockIterator) = sectortype(iter.t)
Dictionaries.gettoken(iter::BlockIterator, c::Sector) = hasblock(iter.t, c), c
Dictionaries.gettokenvalue(iter::BlockIterator, c) = block(iter.t, c)
function Dictionaries.iteratetoken(iter::BlockIterator, state...)
    next = iterate(iter, state...)
    isnothing(next) && return nothing
    (c, _), newstate = next
    return c, newstate
end

# The default sector list supports lookup by position.
const SectorBlocks = BlockIterator{<:Any, <:Indices}
Dictionaries.istokenizable(::SectorBlocks) = true
Dictionaries.tokentype(iter::SectorBlocks) = Dictionaries.tokentype(iter.structure)
Dictionaries.gettoken(iter::SectorBlocks, c::Sector) = gettoken(iter.structure, c)
Dictionaries.iteratetoken(iter::SectorBlocks, state...) = Dictionaries.iteratetoken(iter.structure, state...)
function Dictionaries.gettokenvalue(iter::SectorBlocks, token)
    c = gettokenvalue(iter.structure, token)
    return block(iter.t, c)
end

"""
    struct AdjointBlockIterator{I} <: AbstractBlockIterator

Iterator over the blocks of an adjoint tensor, i.e. the adjoints of the blocks in the iterator
`parent::I` over the blocks of its parent.
"""
struct AdjointBlockIterator{I <: AbstractBlockIterator} <: AbstractBlockIterator
    parent::I
end

function Base.eltype(::Type{AdjointBlockIterator{I}}) where {I}
    K, V = fieldtypes(eltype(I))
    return Pair{K, Base.promote_op(adjoint, V)}
end
Base.length(iter::AdjointBlockIterator) = length(iter.parent)
Base.isdone(iter::AdjointBlockIterator, state...) = Base.isdone(iter.parent, state...)

function Base.iterate(iter::AdjointBlockIterator, state...)
    next = iterate(iter.parent, state...)
    isnothing(next) && return next
    (c, b), newstate = next
    return c => adjoint(b), newstate
end
Dictionaries.istokenizable(iter::AdjointBlockIterator) = Dictionaries.istokenizable(iter.parent)
Dictionaries.tokentype(iter::AdjointBlockIterator) = Dictionaries.tokentype(iter.parent)
Dictionaries.iteratetoken(iter::AdjointBlockIterator, state...) = Dictionaries.iteratetoken(iter.parent, state...)
Dictionaries.gettoken(iter::AdjointBlockIterator, c::Sector) = gettoken(iter.parent, c)
Dictionaries.gettokenvalue(iter::AdjointBlockIterator, token) = adjoint(gettokenvalue(iter.parent, token))

"""
    foreachsector(f, iters::AbstractBlockIterator...)

Call `f(c, tokens)` for every sector `c` in which at least one of the block iterators `iters`
has a block, where `tokens` holds `gettoken(iter, c)`, i.e. a pair `(found, token)`, for each
iterator. `f` decides what a missing block means, and builds the blocks it needs with
`gettokenvalue(iter, token)`.

The loop is behind a function barrier on the block iterators: for a `TensorMap`, it only depends
on the type of its blocks, and not on its spaces or number of indices.
"""
@noinline function foreachsector(f, iters::Vararg{AbstractBlockIterator, N}) where {N}
    for c in SortedSectorUnion(map(keys, iters))
        f(c, map(iter -> gettoken(iter, c), iters))
    end
    return nothing
end

"""
    SortedSectorUnion(sectors::Tuple)

Lazy iterator over the sorted union of the collections of sectors in `sectors`, each of which is
sorted, as the block sectors of a tensor are. It merges them without allocating: its state holds
the next element of each collection.
"""
struct SortedSectorUnion{I <: Sector, T <: Tuple}
    sectors::T
end
SortedSectorUnion(sectors::Tuple) = SortedSectorUnion{eltype(first(sectors)), typeof(sectors)}(sectors)

Base.IteratorSize(::Type{<:SortedSectorUnion}) = Base.SizeUnknown()
Base.eltype(::Type{<:SortedSectorUnion{I}}) where {I} = I

@inline Base.iterate(u::SortedSectorUnion) = _iterate_union(u, map(iterate, u.sectors))
@inline Base.iterate(u::SortedSectorUnion, nexts) = _iterate_union(u, nexts)
@inline function _iterate_union(u::SortedSectorUnion, nexts::Tuple)
    c = _minhead(nexts)
    isnothing(c) && return nothing
    # advance every collection whose next element is `c`
    nexts′ = map(u.sectors, nexts) do cs, next
        @inline
        return (!isnothing(next) && isequal(first(next), c)) ? iterate(cs, last(next)) : next
    end
    return c, nexts′
end
# the smallest next element of the collections, or `nothing` if they are all exhausted
@inline _minhead(::Tuple{}) = nothing
@inline function _minhead(nexts::Tuple)
    a = _minhead(Base.tail(nexts))
    next = first(nexts)
    isnothing(next) && return a
    b = first(next)
    return (isnothing(a) || isless(b, a)) ? b : a
end

# the sectors of a block iterator, sorted, without building its blocks
Base.keys(iter::AbstractBlockIterator) = (c for (c, _) in iter)
Base.keys(iter::BlockIterator{<:AbstractTensorMap}) = blocksectors(iter.t)
Base.keys(iter::AdjointBlockIterator) = keys(iter.parent)

# Scoped internal block views and GPU DataRef release
# ---------------------------------------------------
"""
    release_blockview!(b)

Release any short-lived derived GPU block view created inside TensorKit or downstream
internal loops (decrementing the parent storage's `DataRef` refcount without freeing the
parent). No-op on CPU arrays and non-derived views (including `SubArray`).
"""
@inline release_blockview!(::Any) = nothing
@inline release_blockview!(b::LinearAlgebra.Adjoint) = release_blockview!(parent(b))
@inline release_blockview!(b::LinearAlgebra.Transpose) = release_blockview!(parent(b))
@inline release_blockview!(b::LinearAlgebra.Diagonal) = release_blockview!(b.diag)

const _release_blockview! = release_blockview!

"""
    _has_releasable_storage(data) -> Bool

Internal trait returning `true` when `_release_owned_storage!(data)` frees reusable
backing storage (e.g. `CuVector` device memory). Defaults to `false` on CPU arrays;
specialized to `true` in `TensorKitCUDAExt` / `TensorKitGPUArraysExt`.
"""
@inline _has_releasable_storage(::Any) = false

"""
    _release_owned_storage!(data) -> nothing

Internal hook to eagerly release an exclusively owned storage buffer (e.g. a full-span
`CuVector` with `offset == 0` and `rc == 1`). No-op on CPU and non-CUDA arrays;
specialized in `TensorKitCUDAExt`.
"""
@inline _release_owned_storage!(::Any) = nothing

"""
    _release_derived_storage!(data) -> nothing

Internal hook to release a derived GPU storage view handle (e.g. a `StridedBasis` column
view sharing a backing `DataRef`), decrementing the shared refcount without freeing an
independently owned full-span buffer. No-op on CPU and non-CUDA arrays; specialized in
`TensorKitCUDAExt`.
"""
@inline _release_derived_storage!(::Any) = nothing

# Internal helper: construct a block view into `data` with range `r` and matrix size `sz`.
# On CPU this is identical to `reshape(view(data, r), sz)`.
# GPU extensions specialize `_make_block_mat` / `_make_block_vec` to produce a single-derivation
# view (avoiding the double `derive` of `reshape(view(...))`), which `release_blockview!`
# cleanly decrements back to zero refcount delta on exit.
@inline _make_block_mat(data::AbstractVector, r::UnitRange{Int}, sz::Dims{2}) =
    reshape(view(data, r), sz)
@inline _make_block_vec(data::AbstractVector, r::UnitRange{Int}) = view(data, r)

"""
    blockview_releasable(t) -> Bool

Internal adapter trait indicating whether [`blockview(t, c)`](@ref) returns a short-lived
derived view that internal loops may safely release via [`release_blockview!`](@ref).
Defaults to `false` so the generic fallback `blockview(t, c) = block(t, c)` never releases
storage owned by downstream `AbstractTensorMap` subtypes. Specialized for `TensorMap`,
`DiagonalTensorMap`, `SectorVector`, and `AdjointTensorMap` wrapping a releasable parent.
"""
@inline blockview_releasable(::Any) = false

const _blockview_releasable = blockview_releasable

"""
    blockview(t, c::Sector)

Internal block accessor for short-lived loops. Returns the same matrix/vector block as
`block(t, c)` (single-derivation on GPU) and, when [`blockview_releasable(t)`](@ref) is
`true`, MUST be paired with [`release_blockview!(b)`](@ref) in a `try/finally` (or accessed
via [`foreachblockview`](@ref) / [`with_blockviews`](@ref)) when `b` does not escape.

The generic fallback `blockview(t, c) = block(t, c)` assumes `block` returns a derived
view or a fresh array and keeps `blockview_releasable(t) == false` so internal loops do
not release it; downstream types whose `block` returns owned GPU storage (or that want
eager GPU refcount release in internal loops) must overload `blockview`,
`blockview_releasable`, and (if needed) `release_blockview!`.
"""
@inline blockview(t, c::Sector) = block(t, c)

const _blockview = blockview

# Token-based blockview helpers on `AbstractBlockIterator` for `foreachsector` loops.
# Avoids double-derivation (`reshape(view(...))`) on GPU arrays and returns a compile-time
# constant `_iter_releasable(iter)` (`false` on CPU) so `try/finally` is eliminated on CPU.
@inline _iter_releasable(::AbstractBlockIterator) = false
@inline _iter_releasable(iter::BlockIterator{<:DenseVector, <:Dictionary}) = _has_releasable_storage(iter.t)
@inline _iter_releasable(iter::BlockIterator{<:AbstractTensorMap}) = blockview_releasable(iter.t)
@inline _iter_releasable(iter::AdjointBlockIterator) = _iter_releasable(iter.parent)

@inline _gettokenblockview(iter::AbstractBlockIterator, token) = gettokenvalue(iter, token)
@inline function _gettokenblockview(iter::BlockIterator{<:DenseVector, <:Dictionary}, token)
    sz, r = gettokenvalue(iter.structure, token)
    return _make_block_mat(iter.t, r, sz)
end
@inline _gettokenblockview(iter::AdjointBlockIterator, token) =
    adjoint(_gettokenblockview(iter.parent, token))
@inline _gettokenblockview(iter::BlockIterator{<:AbstractTensorMap}, c) = blockview(iter.t, c)
@inline function _gettokenblockview(iter::SectorBlocks, token)
    c = gettokenvalue(iter.structure, token)
    return blockview(iter.t, c)
end
@inline function _gettokenblockview(iter::BlockIterator{<:AbstractTensorMap, <:Indices}, token)
    c = gettokenvalue(iter.structure, token)
    return blockview(iter.t, c)
end

@inline _with_blockviews(f, c, acc::Tuple) = f(c, acc)
@inline function _with_blockviews(f, c, acc::Tuple, t, rest...)
    b = blockview(t, c)
    if blockview_releasable(t)
        try
            return _with_blockviews(f, c, (acc..., b), rest...)
        finally
            release_blockview!(b)
        end
    else
        return _with_blockviews(f, c, (acc..., b), rest...)
    end
end

"""
    with_blockviews(f, c, ts...)

Acquire temporary block views for sector `c` across `ts...`, invoke `f(c, bs)` with the
tuple of block views `bs`, and release every releasable GPU block view in a `try/finally`
as soon as `f` returns (or on error). Callers MUST NOT retain references to `bs` after `f`
returns.
"""
@inline with_blockviews(f, c, ts...) = _with_blockviews(f, c, (), ts...)

@inline function _same_sectors(s1, s2)::Bool
    s1 === s2 && return true
    length(s1) == length(s2) || return false
    for (a, b) in zip(s1, s2)
        isequal(a, b) || return false
    end
    return true
end
@inline _all_same_sectors(s1, s2) = _same_sectors(s1, s2)
@inline _all_same_sectors(s1, s2, rest...) = _same_sectors(s1, s2) && _all_same_sectors(s1, rest...)

# Hoisted block-structure handle for `foreachblockview` so `TensorMap` / `DiagonalTensorMap` /
# `AdjointTensorMap` / `SectorVector` do not re-fetch `blockstructure(space(t))` on every sector.
@inline _blockview_handle(t) = t
@inline _blockview_from_handle(t, c::Sector) = blockview(t, c)
@inline _handle_releasable(t) = blockview_releasable(t)

@inline _with_blockviews_h(f, c, acc::Tuple) = f(c, acc)
@inline function _with_blockviews_h(f, c, acc::Tuple, h, rest...)
    b = _blockview_from_handle(h, c)
    if _handle_releasable(h)
        try
            return _with_blockviews_h(f, c, (acc..., b), rest...)
        finally
            release_blockview!(b)
        end
    else
        return _with_blockviews_h(f, c, (acc..., b), rest...)
    end
end

"""
    foreachblockview(f, ts...; scheduler = nothing)

Internal scoped block iterator for hot loops. Calls `f(c, bs)` for each coupled sector `c`
with temporary block views `bs`, acquiring each view incrementally and releasing every
acquired releasable GPU block view in a `try/finally` as soon as `f` returns (or on error).
Callers MUST NOT retain references to `bs` after `f` returns.
"""
function foreachblockview(f, t, ts::Vararg{Any, N}; scheduler = nothing) where {N}
    s1 = blocksectors(t)
    ss = map(blocksectors, ts)
    allsectors = _all_same_sectors(s1, ss...) ? s1 : union(s1, ss...)
    h1 = _blockview_handle(t)
    hs = map(_blockview_handle, ts)
    for c in allsectors
        _with_blockviews_h(f, c, (), h1, hs...)
    end
    return nothing
end
function foreachblockview(f, t; scheduler = nothing)
    h = _blockview_handle(t)
    if _handle_releasable(h)
        for c in blocksectors(t)
            b = _blockview_from_handle(h, c)
            try
                f(c, (b,))
            finally
                release_blockview!(b)
            end
        end
    else
        for (c, b) in blocks(t)
            f(c, (b,))
        end
    end
    return nothing
end

const _foreachblock = foreachblockview

# TODO: fast-path when structures are the same?
# TODO: implement scheduler
"""
    foreachblock(f, ts::AbstractTensorMap...; [scheduler])

Apply `f` to each block of `t` and the corresponding blocks of `ts`.
Optionally, `scheduler` can be used to parallelize the computation.
This function is equivalent to the following loop:

```julia
for c in union(blocksectors.(ts)...)
    bs = map(t -> block(t, c), ts)
    f(c, bs)
end
```
"""
function foreachblock(f, t, ts::Vararg{Any, N}; scheduler = nothing) where {N}
    tensors = (t, ts...)
    allsectors = union(map(blocksectors, tensors)...)
    foreach(allsectors) do c
        return f(c, map(x -> block(x, c), tensors))
    end
    return nothing
end
function foreachblock(f, t; scheduler = nothing)
    foreach(blocks(t)) do (c, b)
        return f(c, (b,))
    end
    return nothing
end

function show_blocks(io, mime::MIME"text/plain", iter; maytruncate::Bool = true)
    if maytruncate && get(io, :limit, false)
        numlinesleft, numcols = get(io, :displaysize, displaysize(io))::Tuple{Int, Int}
        numlinesleft -= 2 # lines of headers have already been subtracted, but not the 2 spare lines for old and new prompts
        minlinesperblock = 7 # aim to have at least this many lines per printed block (= 5 lines for the actual matrix)
        minnumberofblocks = clamp(length(iter), 1, 3) # aim to show at least this many blocks
        truncateblocks = sum(cb -> min(size(cb[2], 1) + 2, minlinesperblock), iter; init = 0) > numlinesleft
        maxnumlinesperblock = max(div(numlinesleft - 2 * truncateblocks, minnumberofblocks), minlinesperblock)
        # aim to show at least minnumberofblocks, but not if this means that there would be less than minlinesperblock
        # deduct two lines for a truncation message (and newline) if needed
        for (n, (c, b)) in enumerate(iter)
            n == 1 || print(io, "\n\n")
            numlinesneeded = min(size(b, 1) + 2, maxnumlinesperblock)
            if numlinesleft >= numlinesneeded + 2 * truncateblocks
                # we can still print at least this block, and have two lines for
                # the truncation message (and its newline) if it is required
                print(io, " * ", c, " => ")
                newio = IOContext(io, :displaysize => (maxnumlinesperblock - 1 + 3, numcols))
                # subtract 1 line for the newline, but add 3 because of how matrices are printed
                show(newio, mime, b)
                numlinesleft -= numlinesneeded
            else
                print(io, " * ", "  \u2026   [output of ", length(iter) - n + 1, " more block(s) truncated]")
                break
            end
        end
    else
        first = true
        for (c, b) in iter
            first || print(io, "\n\n")
            print(io, " * ", c, " => ")
            show(io, mime, b)
            first = false
        end
    end
    return nothing
end

function show_blocks(io, iter)
    print(io, "(")
    Base.join(io, iter, ", ")
    print(io, ")")
    return nothing
end

function Base.summary(io::IO, b::BlockIterator)
    print(io, "blocks(")
    Base.showarg(io, b.t, false)
    print(io, ")")
    return nothing
end

function Base.summary(io::IO, b::AdjointBlockIterator)
    print(io, "adjoint of ")
    summary(io, b.parent)
    return nothing
end

function Base.show(io::IO, mime::MIME"text/plain", b::AbstractBlockIterator)
    summary(io, b)
    println(io, ":")
    (numlines, numcols) = get(io, :displaysize, displaysize(io))::Tuple{Int, Int}
    newio = IOContext(io, :displaysize => (numlines - 1, numcols))
    show_blocks(newio, mime, b; maytruncate = false)
    return nothing
end

# Positional subblock collections
# -------------------------------
# These address subblocks by their position in the canonical order of `fusiontrees(space(t))`,
# hoisting the space-level lookups out of the individual accesses.

"""
    struct SubblockIterator{T <: AbstractTensorMap, S}
    SubblockIterator(t::AbstractTensorMap)

Collection of the subblocks of a tensor of type `T`, indexable both by fusion tree pair and by
token, i.e. by the position in the canonical order of [`fusiontrees`](@ref), and iterating over
`(f₁, f₂) => subblock` pairs. This is what [`subblocks`](@ref) returns.

This object additionally has a `structure` field which can be used to precompute data that facilitates
fast indexing/iteration. By default this only holds the fusion tree pairs, but it can be any dictionary
mapping those onto the data needed to address the relevant subblocks, as `TensorMap` does.
"""
struct SubblockIterator{T <: AbstractTensorMap, S}
    t::T
    structure::S
end

# default just holds the set of fusiontrees for fast iteration and mapping index to fusiontree
SubblockIterator(t::AbstractTensorMap) = SubblockIterator(t, fusiontrees(t))

storagetype(::Type{<:SubblockIterator{T}}) where {T} = storagetype(T)

Base.IteratorSize(::SubblockIterator) = Base.HasLength()
Base.IteratorEltype(::SubblockIterator) = Base.HasEltype()
Base.eltype(::Type{<:SubblockIterator{T}}) where {T} = Pair{fusiontreetype(T), subblocktype(T)}
Base.length(iter::SubblockIterator) = length(iter.structure)
Base.firstindex(::SubblockIterator) = 1
Base.lastindex(iter::SubblockIterator) = length(iter)
Base.isdone(iter::SubblockIterator, i::Int = 1) = i > length(iter)

@propagate_inbounds Base.getindex(iter::SubblockIterator, i::Int) =
    subblock(iter.t, gettokenvalue(keys(iter.structure), i))
@propagate_inbounds Base.getindex(iter::SubblockIterator, f::FusionTreePair) = subblock(iter.t, f)

function Base.iterate(iter::SubblockIterator, i::Int = 1)
    i > length(iter) && return nothing
    @inbounds return gettokenvalue(keys(iter.structure), i) => iter[i], i + 1
end

function Base.showarg(io::IO, iter::SubblockIterator, toplevel::Bool)
    print(io, "subblocks(")
    Base.showarg(io, iter.t, false)
    print(io, ")")
    return nothing
end
function Base.summary(io::IO, iter::SubblockIterator)
    Base.showarg(io, iter, true)
    return nothing
end

function show_subblocks(io::IO, mime::MIME"text/plain", iter::SubblockIterator)
    if FusionStyle(sectortype(iter.t)) isa UniqueFusion
        first = true
        for ((f₁, f₂), b) in iter
            first || print(io, "\n\n")
            print(io, " * ", f₁.uncoupled, " ← ", f₂.uncoupled, " => ")
            show(io, mime, b)
            first = false
        end
    else
        first = true
        for ((f₁, f₂), b) in iter
            first || print(io, "\n\n")
            print(io, " * ", (f₁, f₂), " => ")
            show(io, mime, b)
            first = false
        end
    end
    return nothing
end

function Base.show(io::IO, mime::MIME"text/plain", iter::SubblockIterator)
    summary(io, iter)
    println(io, ":")
    show_subblocks(io, mime, iter)
    return nothing
end

"""
    struct StridedSubblocks{A <: DenseVector, N}
    StridedSubblocks(t::TensorMap)

Sector-independent, integer-indexable collection of the subblocks of a `TensorMap`, as `StridedView`s into its flat data vector.
Subblock `i` corresponds to the `i`th fusion tree pair in the canonical order of [`fusiontrees`](@ref).

This is the data structure consumed by the index manipulation kernels, whose type does not depend on the sectortype of `t`:
it only carries the storage type `A` of the flat data vector and the number of indices `N` of the subblocks.
As a result, the kernels do not have to be recompiled for each new symmetry type.
"""
struct StridedSubblocks{A <: DenseVector, N}
    data::A
    structure::Vector{StridedStructure{N}}
    # store the data as `StridedView` parents it, so that `A` is also the parent type of the views
    function StridedSubblocks(data::DenseVector, structure::Vector{StridedStructure{N}}) where {N}
        data′ = parent(StridedView(data))
        return new{typeof(data′), N}(data′, structure)
    end
end

storagetype(::Type{StridedSubblocks{A, N}}) where {A, N} = A

Base.length(s::StridedSubblocks) = length(s.structure)
Base.firstindex(s::StridedSubblocks) = 1
Base.lastindex(s::StridedSubblocks) = length(s)
Base.eltype(::Type{StridedSubblocks{A, N}}) where {A, N} = StridedView{eltype(A), N, A, typeof(identity)}

Base.@propagate_inbounds function Base.getindex(s::StridedSubblocks, i::Int)
    sz, str, offset = s.structure[i]
    return StridedView(s.data, sz, str, offset)
end

function Base.iterate(s::StridedSubblocks, i::Int = 1)
    i > length(s) && return nothing
    return @inbounds(s[i]), i + 1
end
