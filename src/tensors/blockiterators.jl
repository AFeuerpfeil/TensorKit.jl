"""
    struct BlockIterator{T<:AbstractTensorMap,S}

Iterator over the blocks of type `T`, possibly holding some pre-computed data of type `S`
"""
struct BlockIterator{T <: AbstractTensorMap, S}
    t::T
    structure::S
end

Base.IteratorSize(::BlockIterator) = Base.HasLength()
Base.IteratorEltype(::BlockIterator) = Base.HasEltype()
Base.eltype(::Type{<:BlockIterator{T}}) where {T} = Pair{sectortype(T), blocktype(T)}
Base.length(iter::BlockIterator) = length(iter.structure)
Base.isdone(iter::BlockIterator, state...) = Base.isdone(iter.structure, state...)

"""
    _release_blockview!(b)

Release any short-lived derived GPU block view created inside TensorKit internal loops
(decrementing the parent storage's `DataRef` refcount without freeing the parent).
No-op on CPU arrays and non-derived views (including `SubArray`).
"""
@inline _release_blockview!(::Any) = nothing
@inline _release_blockview!(b::LinearAlgebra.Adjoint) = _release_blockview!(parent(b))
@inline _release_blockview!(b::LinearAlgebra.Transpose) = _release_blockview!(parent(b))
@inline _release_blockview!(b::LinearAlgebra.Diagonal) = _release_blockview!(b.diag)

"""
    _has_releasable_storage(data) -> Bool

Internal trait returning `true` when `_release_owned_storage!(data)` frees reusable
backing storage (e.g. `CuVector` device memory). Defaults to `false` on CPU arrays;
specialized to `true` in `TensorKitCUDAExt`.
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
# view (avoiding the double `derive` of `reshape(view(...))`), which `_release_blockview!`
# cleanly decrements back to zero refcount delta on exit.
@inline _make_block_mat(data::AbstractVector, r::UnitRange{Int}, sz::Dims{2}) =
    reshape(view(data, r), sz)
@inline _make_block_vec(data::AbstractVector, r::UnitRange{Int}) = view(data, r)

"""
    _blockview_releasable(t) -> Bool

Internal trait indicating whether `_blockview(t, c)` returns a short-lived derived view
that internal loops may safely release via `_release_blockview!`. Defaults to `false` so
the generic fallback `_blockview(t, c) = block(t, c)` never releases storage owned by
downstream `AbstractTensorMap` subtypes. Specialized to `true` for `TensorMap`,
`DiagonalTensorMap`, `SectorVector`, and `AdjointTensorMap` wrapping a releasable parent.
"""
@inline _blockview_releasable(::Any) = false

"""
    _blockview(t, c::Sector)

Internal block accessor for short-lived loops. Returns the same matrix/vector block as
`block(t, c)` (single-derivation on GPU) and, when `_blockview_releasable(t)` is `true`,
MUST be paired with `_release_blockview!(b)` in a `try/finally` (or accessed via
`_foreachblock`) when `b` does not escape the caller.

The generic fallback `_blockview(t, c) = block(t, c)` assumes `block` returns a derived
view or a fresh array and keeps `_blockview_releasable(t) == false` so internal loops do
not release it; downstream types whose `block` returns owned GPU storage (or that want
eager GPU refcount release in internal loops) must overload `_blockview`,
`_blockview_releasable`, and (if needed) `_release_blockview!`.
"""
@inline _blockview(t, c::Sector) = block(t, c)

@inline _with_blockviews(f, c, acc::Tuple) = f(c, acc)
@inline function _with_blockviews(f, c, acc::Tuple, t, rest...)
    b = _blockview(t, c)
    try
        return _with_blockviews(f, c, (acc..., b), rest...)
    finally
        _blockview_releasable(t) && _release_blockview!(b)
    end
end

"""
    _foreachblock(f, ts...; scheduler = nothing)

Internal scoped block iterator for hot loops. Calls `f(c, bs)` for each coupled sector `c`
with temporary block views `bs`, acquiring each view incrementally and releasing every
acquired releasable GPU block view in a `try/finally` as soon as `f` returns (or on error).
Callers MUST NOT retain references to `bs` after `f` returns.
"""
function _foreachblock(f, t, ts::Vararg{Any, N}; scheduler = nothing) where {N}
    tensors = (t, ts...)
    allsectors = union(map(blocksectors, tensors)...)
    for c in allsectors
        _with_blockviews(f, c, (), t, ts...)
    end
    return nothing
end
function _foreachblock(f, t; scheduler = nothing)
    for c in blocksectors(t)
        b = _blockview(t, c)
        try
            f(c, (b,))
        finally
            _blockview_releasable(t) && _release_blockview!(b)
        end
    end
    return nothing
end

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

function Base.show(io::IO, mime::MIME"text/plain", b::BlockIterator)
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
