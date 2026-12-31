# Implement full TensorOperations.jl interface
#----------------------------------------------
TO.tensorstructure(t::AbstractTensorMap) = space(t)
function TO.tensorstructure(t::AbstractTensorMap, iA::Int, conjA::Bool)
    return !conjA ? space(t, iA) : conj(space(t, iA))
end

@inline _tensoralloc_storage(::Type{A}, n, istemp::Val, allocator) where {A} =
    TO.tensoralloc(A, n, istemp, allocator)

function TO.tensoralloc(
        ::Type{TT}, structure::TensorMapSpace, istemp::Val, allocator = TO.DefaultAllocator()
    ) where {TT <: AbstractTensorMap}
    A = storagetype(TT)
    data = _tensoralloc_storage(A, dim(structure), istemp, allocator)
    TT′ = tensormaptype(spacetype(structure), numout(structure), numin(structure), typeof(data))
    return TT′(data, structure)
end

function TO.tensorfree!(t::TensorMap, allocator = TO.DefaultAllocator())
    TO.tensorfree!(t.data, allocator)
    return nothing
end

# Only call `tensorfree!` on owned temporaries (the same contract as for `TensorMap`);
# this forwards directly to freeing the underlying parent tensor.
function TO.tensorfree!(t::AdjointTensorMap, allocator = TO.DefaultAllocator())
    TO.tensorfree!(parent(t), allocator)
    return nothing
end

TO.tensorscalar(t::AbstractTensorMap) = scalar(t)

function _canonicalize(
        p::Index2Tuple{N₁, N₂}, ::AbstractTensorMap{<:IndexSpace, N₁, N₂}
    ) where {N₁, N₂}
    return p
end
_canonicalize(p::Index2Tuple, t::AbstractTensorMap) = _canonicalize(linearize(p), t)
function _canonicalize(p::IndexTuple, t::AbstractTensorMap)
    p₁ = TupleTools.getindices(p, codomainind(t))
    p₂ = TupleTools.getindices(p, domainind(t))
    return (p₁, p₂)
end

# Whether a tensor can be viewed as a single contiguous array, such that
# the fusiontree machinery can be bypassed and act directly on the `t[]` view.
# Restrict fast path to concrete `ComplexSpace`/`CartesianSpace` so abstract `S`
# (e.g. `MPSKitModels`) never speculatively infers dead `Strided` code.
const _ArrayViewSpace = Union{ComplexSpace, CartesianSpace}

has_array_view(t) = has_array_view(typeof(t))
has_array_view(::Type) = false
has_array_view(::Type{<:TensorMap{<:Any, S}}) where {S <: _ArrayViewSpace} = isconcretetype(S)
has_array_view(::Type{T}) where {T <: AdjointTensorMap} = has_array_view(parenttype(T))

@inline function _array_view_contract!(
        C::Union{TensorMap{<:Any, S}, AdjointTensorMap{<:Any, S, <:Any, <:Any, <:TensorMap{<:Any, S}}},
        A::Union{TensorMap{<:Any, S}, AdjointTensorMap{<:Any, S, <:Any, <:Any, <:TensorMap{<:Any, S}}},
        pA::Index2Tuple, conjA::Bool,
        B::Union{TensorMap{<:Any, S}, AdjointTensorMap{<:Any, S, <:Any, <:Any, <:TensorMap{<:Any, S}}},
        pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, α::Number, β::Number,
        backend, allocator
    ) where {S <: _ArrayViewSpace}
    TO.tensorcontract!(C[], A[], pA, conjA, B[], pB, conjB, pAB, α, β, backend, allocator)
    return C
end
@noinline function _array_view_contract!(
        @nospecialize(C::AbstractTensorMap),
        @nospecialize(A::AbstractTensorMap), pA::Index2Tuple, conjA::Bool,
        @nospecialize(B::AbstractTensorMap), pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, @nospecialize(α::Number), @nospecialize(β::Number),
        @nospecialize(backend), @nospecialize(allocator)
    )
    TO.tensorcontract!(C[], A[], pA, conjA, B[], pB, conjB, pAB, α, β, backend, allocator)
    return C
end

# tensoradd!
function TO.tensoradd!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        α::Number, β::Number,
        backend, allocator
    )
    tdst, tsrc, p, _, conjA′, α′, β′ = unwrap_adjoints(C, A, _canonicalize(pA, C), nothing, conjA, α, β)
    _braid!(tdst, tsrc, p, conjA′, allind(tsrc), _notwist(tdst), α′, β′, backend, allocator)
    return C
end

function TO.tensoradd_type(
        TC, A::AbstractTensorMap, ::Index2Tuple{N₁, N₂}, ::Bool
    ) where {N₁, N₂}
    M = similarstoragetype(A, promote_permute(TC, sectortype(A)))
    return tensormaptype(spacetype(A), N₁, N₂, M)
end

function TO.tensoradd_structure(
        A::AbstractTensorMap, pA::Index2Tuple{N₁, N₂}, conjA::Bool
    ) where {N₁, N₂}
    # don't use `permute` as this is also used when indices are traced
    return _select_conj(space(A), pA, conjA)
end

# tensortrace!
@inline function _unwrap_trace_adjoints(
        tdst::AbstractTensorMap, tsrc::AbstractTensorMap, p::Index2Tuple, q::Index2Tuple, α, β
    )
    tsrc′, p′, q′, conjsrc = tsrc isa AdjointTensorMap ?
        (parent(tsrc), adjointtensorindices(tsrc, p), adjointtensorindices(tsrc, q), true) :
        (tsrc, p, q, false)
    if tdst isa AdjointTensorMap
        return (parent(tdst), tsrc′, (p′[2], p′[1]), (q′[2], q′[1]), !conjsrc, conj(α), conj(β))
    else
        return (tdst, tsrc′, p′, q′, conjsrc, α, β)
    end
end

function TO.tensortrace!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, p::Index2Tuple, q::Index2Tuple,
        conjA::Bool,
        α::Number, β::Number, backend, allocator
    )
    p_can = _canonicalize(p, C)
    if conjA
        if allocator isa TO.DefaultAllocator
            trace_permute!(C, adjoint(A), adjointtensorindices(A, p_can), adjointtensorindices(A, q), α, β, backend)
        else
            trace_permute!(C, adjoint(A), adjointtensorindices(A, p_can), adjointtensorindices(A, q), α, β, backend, allocator)
        end
    else
        if allocator isa TO.DefaultAllocator
            trace_permute!(C, A, p_can, q, α, β, backend)
        else
            trace_permute!(C, A, p_can, q, α, β, backend, allocator)
        end
    end
    return C
end

# tensorcontract!
function spacecheck_contract(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple
    )
    return spacecheck_contract(space(C), space(A), pA, conjA, space(B), pB, conjB, pAB)
end
@noinline function spacecheck_contract(
        VC::TensorMapSpace,
        VA::TensorMapSpace, pA::Index2Tuple, conjA::Bool,
        VB::TensorMapSpace, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple
    )
    check_spacetype(VC, VA, VB)
    TO.tensorcontract(VA, pA, conjA, VB, pB, conjB, pAB) == VC ||
        throw(
        SpaceMismatch(
            lazy"""
            incompatible spaces for `tensorcontract(VA, $pA, $conjA, VB, $pB, $conjB, $pAB) -> VC`
            VA = $VA
            VB = $VB
            VC = $VC
            """
        )
    )
    return nothing
end

@inline _unwrap_conj(t::AbstractTensorMap, p::Index2Tuple, c::Bool) = (t, p, c)
@inline function _unwrap_conj(t::AdjointTensorMap, p::Index2Tuple, c::Bool)
    return (parent(t), adjointtensorindices(t, p), !c)
end

function TO.tensorcontract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, α::Number, β::Number,
        backend, allocator
    )
    pAB′ = _canonicalize(pAB, C)
    @boundscheck spacecheck_contract(C, A, pA, conjA, B, pB, conjB, pAB′)
    if all(has_array_view, (C, A, B))
        return _array_view_contract!(C, A, pA, conjA, B, pB, conjB, pAB′, α, β, backend, allocator)
    end
    A′, pA′, conjA′ = _unwrap_conj(A, pA, conjA)
    B′, pB′, conjB′ = _unwrap_conj(B, pB, conjB)
    _contract!(C, A′, pA′, conjA′, B′, pB′, conjB′, pAB′, α, β, backend, allocator)
    return C
end

function TO.tensorcontract_type(
        TC,
        A::AbstractTensorMap, ::Index2Tuple, ::Bool,
        B::AbstractTensorMap, ::Index2Tuple, ::Bool,
        ::Index2Tuple{N₁, N₂}
    ) where {N₁, N₂}
    S = check_spacetype(A, B)
    M = promote_storagetype(promote_permute(TC, sectortype(S)), A, B)
    return tensormaptype(S, N₁, N₂, M)
end

function TO.tensorcontract_structure(
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple{N₁, N₂}
    ) where {N₁, N₂}
    sA = TO.tensoradd_structure(A, pA, conjA)
    sB = TO.tensoradd_structure(B, pB, conjB)
    return permute(compose(sA, sB), pAB)
end

function TO.checkcontractible(
        tA::AbstractTensorMap, iA::Int, conjA::Bool,
        tB::AbstractTensorMap, iB::Int, conjB::Bool,
        label
    )
    sA = TO.tensorstructure(tA, iA, conjA)'
    sB = TO.tensorstructure(tB, iB, conjB)
    sA == sB ||
        throw(SpaceMismatch("incompatible spaces for $label: $sA ≠ $sB"))
    return nothing
end

TO.tensorcost(t::AbstractTensorMap, i::Int) = dim(space(t, i))

#----------------
# IMPLEMENTATONS
#----------------

# Trace implementation
#----------------------
"""
    trace_permute!(tdst::AbstractTensorMap, tsrc::AbstractTensorMap,
                   (p₁, p₂)::Index2Tuple, (q₁, q₂)::Index2Tuple,
                   α::Number, β::Number,
                   backend = TO.DefaultBackend(), allocator = TO.DefaultAllocator())

Return the updated `tdst`, which is the result of adding `α * tsrc` to `tdst` after permuting
the indices of `tsrc` according to `(p₁, p₂)` and furthermore tracing the indices in `q₁` and `q₂`.
"""
@noinline function trace_permute!(
        tdst::AbstractTensorMap,
        tsrc::AbstractTensorMap, (p₁, p₂)::Index2Tuple, (q₁, q₂)::Index2Tuple,
        α::Number, β::Number,
        backend = TO.DefaultBackend(), allocator = TO.DefaultAllocator()
    )
    tdst′, tsrc′, p′, q′, conjsrc, α′, β′ = _unwrap_trace_adjoints(tdst, tsrc, (p₁, p₂), (q₁, q₂), α, β)
    _trace_permute_impl!(tdst′, tsrc′, p′, q′, conjsrc, α′, β′, backend, allocator)
    return tdst
end

@propagate_inbounds function _trace_permute_impl!(
        tdst::AbstractTensorMap,
        tsrc::AbstractTensorMap, (p₁, p₂)::Index2Tuple, (q₁, q₂)::Index2Tuple,
        conjsrc::Bool, α::Number, β::Number, backend, allocator
    )
    # some input checks
    S = check_spacetype(tdst, tsrc)
    I = sectortype(S)
    if !(BraidingStyle(I) isa SymmetricBraiding)
        throw(SectorMismatch("only tensors with symmetric braiding rules can be contracted; try `@planar` instead"))
    end
    (N₃ = length(q₁)) == length(q₂) ||
        throw(IndexError("number of trace indices does not match"))

    @boundscheck begin
        space(tdst) == _select_conj(space(tsrc), (p₁, p₂), conjsrc) ||
            throw(SpaceMismatch("trace: tsrc = $(codomain(tsrc))←$(domain(tsrc)),
                    tdst = $(codomain(tdst))←$(domain(tdst)), p₁ = $(p₁), p₂ = $(p₂)"))
        all(i -> space(tsrc, q₁[i]) == dual(space(tsrc, q₂[i])), 1:N₃) ||
            throw(SpaceMismatch("trace: tsrc = $(codomain(tsrc))←$(domain(tsrc)),
                    q₁ = $(q₁), q₂ = $(q₂)"))
    end

    T = scalartype(tdst)
    α′ = _normalize_scalar(T, α)
    β′ = _normalize_scalar(T, β)

    @timeit_debug GLOBAL_TIMER "trace_permute!" begin
        if all(has_array_view, (tdst, tsrc))
            TO.tensortrace!(tdst[], tsrc[], (p₁, p₂), (q₁, q₂), conjsrc, α′, β′, backend, allocator)
        elseif conjsrc
            _trace_permute!(FusionStyle(I), tdst, tsrc, (p₁, p₂), (q₁, q₂), Val(true), α′, β′, backend, allocator)
        else
            _trace_permute!(FusionStyle(I), tdst, tsrc, (p₁, p₂), (q₁, q₂), Val(false), α′, β′, backend, allocator)
        end
    end

    return tdst
end

function _trace_permute!(
        ::UniqueFusion, tdst::AbstractTensorMap, tsrc::AbstractTensorMap,
        (p₁, p₂), (q₁, q₂), ::Val{conjsrc}, α, β, backend, allocator
    ) where {conjsrc}
    scale!(tdst, β)
    r₁, r₂ = (p₁..., q₁...), (p₂..., q₂...)
    N₁, N₂ = length(p₁), length(p₂)
    Vsrc = conjsrc ? space(tsrc)' : space(tsrc)
    r₁′, r₂′ = conjsrc ? adjointtensorindices(tsrc, (r₁, r₂)) : (r₁, r₂)

    @timeit_debug GLOBAL_TIMER "dense: trace" for (f₁, f₂) in fusiontrees(Vsrc)
        (f₁′, f₂′), coeff = permute((f₁, f₂), (r₁′, r₂′))
        f₁′′, g₁ = split(f₁′, N₁)
        f₂′′, g₂ = split(f₂′, N₂)
        g₁ == g₂ || continue
        coeff *= dim(g₁.coupled) / dim(g₁.uncoupled[1])
        for i in 2:length(g₁.uncoupled)
            if !(g₁.isdual[i])
                coeff *= twist(g₁.uncoupled[i])
            end
        end
        C = tdst[f₁′′, f₂′′]
        A = conjsrc ? tsrc[f₂, f₁] : tsrc[f₁, f₂]
        α′ = α * coeff
        TO.tensortrace!(C, A, (p₁, p₂), (q₁, q₂), conjsrc, α′, One(), backend, allocator)
    end

    return tdst
end

function _trace_permute!(
        ::FusionStyle, tdst::AbstractTensorMap, tsrc::AbstractTensorMap,
        (p₁, p₂), (q₁, q₂), ::Val{conjsrc}, α, β, backend, allocator
    ) where {conjsrc}
    scale!(tdst, β)
    r₁, r₂ = (p₁..., q₁...), (p₂..., q₂...)
    N₁, N₂ = length(p₁), length(p₂)
    Vsrc = conjsrc ? space(tsrc)' : space(tsrc)
    r₁′, r₂′ = conjsrc ? adjointtensorindices(tsrc, (r₁, r₂)) : (r₁, r₂)

    for src in fusionblocks(Vsrc)
        dst, U = permute(src, (r₁′, r₂′))
        @timeit_debug GLOBAL_TIMER "dense: trace" for (i, (f₁, f₂)) in enumerate(fusiontrees(src))
            for (j, (f₁′, f₂′)) in enumerate(fusiontrees(dst))
                coeff = U[j, i]
                iszero(coeff) && continue
                f₁′′, g₁ = split(f₁′, N₁)
                f₂′′, g₂ = split(f₂′, N₂)
                g₁ == g₂ || continue
                coeff *= dim(g₁.coupled) / dim(g₁.uncoupled[1])
                for i in 2:length(g₁.uncoupled)
                    if !(g₁.isdual[i])
                        coeff *= twist(g₁.uncoupled[i])
                    end
                end
                C = tdst[f₁′′, f₂′′]
                A = conjsrc ? tsrc[f₂, f₁] : tsrc[f₁, f₂]
                α′ = α * coeff
                TO.tensortrace!(C, A, (p₁, p₂), (q₁, q₂), conjsrc, α′, One(), backend, allocator)
            end
        end
    end

    return tdst
end

# Contract implementation
#-------------------------
# TODO: contraction with either A or B a rank (1, 1) tensor does not require to
# permute the fusion tree and should therefore be special cased. This will speed
# up MPS algorithms
""" 
    contract!(C::AbstractTensorMap,
              A::AbstractTensorMap, (oindA, cindA)::Index2Tuple,
              B::AbstractTensorMap, (cindB, oindB)::Index2Tuple,
              (p₁, p₂)::Index2Tuple,
              α::Number, β::Number,
              backend, allocator)

Return the updated `C`, which is the result of adding `α * A * B` to `C` after permuting
the indices of `A` and `B` according to `(oindA, cindA)` and `(cindB, oindB)` respectively.
"""
function contract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple,
        B::AbstractTensorMap, pB::Index2Tuple,
        pAB::Index2Tuple, α::Number, β::Number,
        backend, allocator
    )
    A′, pA′, conjA′ = _unwrap_conj(A, pA, false)
    B′, pB′, conjB′ = _unwrap_conj(B, pB, false)
    return _contract!(C, A′, pA′, conjA′, B′, pB′, conjB′, pAB, α, β, backend, allocator)
end

@inline function _dispatch_blas_contract!(
        C, A, pA, conjA::Bool, B, pB, conjB::Bool, pAB, α, β, backend, allocator
    )
    if !conjA && !conjB
        return blas_contract!(C, A, pA, B, pB, pAB, α, β, backend, allocator)
    elseif conjA && !conjB
        return blas_contract!(C, adjoint(A), adjointtensorindices(A, pA), B, pB, pAB, α, β, backend, allocator)
    elseif !conjA && conjB
        return blas_contract!(C, A, pA, adjoint(B), adjointtensorindices(B, pB), pAB, α, β, backend, allocator)
    else
        return blas_contract!(C, adjoint(A), adjointtensorindices(A, pA), adjoint(B), adjointtensorindices(B, pB), pAB, α, β, backend, allocator)
    end
end

function _contract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, α::Number, β::Number,
        backend, allocator
    )
    length(pA[2]) == length(pB[1]) ||
        throw(IndexError("number of contracted indices does not match"))

    @timeit_debug GLOBAL_TIMER "contract!" begin
        # find optimal contraction scheme by checking the following options:
        # - sorting the contracted inds of A or B to avoid permutations
        # - contracting B with A instead to avoid permutations
        pA′, pB′, pA″, pB″, pAB′ = _contract_candidates(pA, pB, pAB)

        # dims are permutation-invariant, so compute them once here rather than in every memcost call
        dA, dB, dC = dim(A), dim(B), dim(C)

        # keep order A en B, check possibilities for cind
        memcost1 = _contract_memcost(dA, dB, dC, C, A, pA′, conjA, B, pB′, conjB, pAB)
        memcost2 = _contract_memcost(dA, dB, dC, C, A, pA″, conjA, B, pB″, conjB, pAB)

        # reverse order A en B, check possibilities for cind
        memcost3 = _contract_memcost(dB, dA, dC, C, B, reverse(pB′), conjB, A, reverse(pA′), conjA, pAB′)
        memcost4 = _contract_memcost(dB, dA, dC, C, B, reverse(pB″), conjB, A, reverse(pA″), conjA, pAB′)

        return if min(memcost1, memcost2) <= min(memcost3, memcost4)
            if memcost1 <= memcost2
                return _dispatch_blas_contract!(C, A, pA′, conjA, B, pB′, conjB, pAB, α, β, backend, allocator)
            else
                return _dispatch_blas_contract!(C, A, pA″, conjA, B, pB″, conjB, pAB, α, β, backend, allocator)
            end
        else
            if memcost3 <= memcost4
                return _dispatch_blas_contract!(C, B, reverse(pB′), conjB, A, reverse(pA′), conjA, pAB′, α, β, backend, allocator)
            else
                return _dispatch_blas_contract!(C, B, reverse(pB″), conjB, A, reverse(pA″), conjA, pAB′, α, β, backend, allocator)
            end
        end
    end
end

# @noinline to avoid specialization
@noinline function _contract_candidates(pA::Index2Tuple, pB::Index2Tuple, pAB::Index2Tuple)
    N₁, N₂ = length(pA[1]), length(pB[2])

    qA = TupleTools.sortperm(pA[2])
    pA′ = Base.setindex(pA, TupleTools.getindices(pA[2], qA), 2)
    pB′ = Base.setindex(pB, TupleTools.getindices(pB[1], qA), 1)

    qB = TupleTools.sortperm(pB[1])
    pA″ = Base.setindex(pA, TupleTools.getindices(pA[2], qB), 2)
    pB″ = Base.setindex(pB, TupleTools.getindices(pB[1], qB), 1)

    pAB′ = (
        map(n -> ifelse(n > N₁, n - N₁, n + N₂), pAB[1]),
        map(n -> ifelse(n > N₁, n - N₁, n + N₂), pAB[2]),
    )
    return pA′, pB′, pA″, pB″, pAB′
end

function _contract_memcost(dimA, dimB, dimC, C, A, pA, conjA::Bool, B, pB, conjB::Bool, pAB)
    ipAB = TO.oindABinC(pAB, pA, pB)
    return dimA * (!_isblascontractable(A, pA, conjA) || scalartype(A) !== scalartype(C)) +
        dimB * (!_isblascontractable(B, pB, conjB) || scalartype(B) !== scalartype(C)) +
        dimC * !TO.isblasdestination(C, ipAB)
end

@inline function _isblascontractable(A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool)
    return TO.isblascontractable(A, conjA ? reverse(pA) : pA)
end

function TO.isblascontractable(A::AbstractTensorMap, pA::Index2Tuple)
    return scalartype(A) <: LinearAlgebra.BlasFloat && has_shared_permute(A, pA)
end
function TO.isblasdestination(A::AbstractTensorMap, ipAB::Index2Tuple)
    return scalartype(A) <: LinearAlgebra.BlasFloat && has_shared_permute(A, ipAB)
end

# `tdst = twist(permute(tsrc, p), twistmask)`, with the twist folded into the coefficients of the permutation
function permute_twist!(
        tdst::AbstractTensorMap, tsrc::AbstractTensorMap, p::Index2Tuple,
        conjsrc::Bool, twistmask, backend, allocator
    )
    tsrc′, p′, _, conjsrc′ = _unwrap_source(tsrc, p, nothing, conjsrc)
    return _braid!(tdst, tsrc′, p′, conjsrc′, allind(tsrc′), twistmask, One(), Zero(), backend, allocator)
end
function permute_twist!(tdst::AbstractTensorMap, tsrc::AbstractTensorMap, p::Index2Tuple, twistmask, backend, allocator)
    return permute_twist!(tdst, tsrc, p, false, twistmask, backend, allocator)
end

# fermionic contractions need a twist of the contracted legs of either `A` or `B`:
# twist the one that is copied anyway, or the smallest if neither or both are copied
function contraction_twistmasks(A, pA, conjA::Bool, B, pB, conjB::Bool, copyA::Bool, copyB::Bool)
    twists = map(i -> isdual(TO.tensorstructure(B, i, conjB)), pB[1])
    notwistA, notwistB = map(Returns(false), linearize(pA)), map(Returns(false), linearize(pB))
    (BraidingStyle(sectortype(B)) isa Fermionic && any(twists)) || return notwistA, notwistB
    twistA = copyA ⊻ copyB ? copyA : dim(A) < dim(B)
    return twistA ? ((map(Returns(false), pA[1])..., twists...), notwistB) :
        (notwistA, (twists..., map(Returns(false), pB[2])...))
end
function contraction_twistmasks(A, pA, B, pB, copyA::Bool, copyB::Bool)
    return contraction_twistmasks(A, pA, false, B, pB, false, copyA, copyB)
end

@inline function _blas_blockstructure(t::TensorMap, p::Index2Tuple, conjt::Bool)
    p_blk = conjt ? reverse(p) : p
    return p_blk == (codomainind(t), domainind(t)) ? blockstructure(space(t)) : blockstructure(permute(space(t), p_blk))
end

@noinline function blas_contract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple,
        B::AbstractTensorMap, pB::Index2Tuple,
        pAB::Index2Tuple, α, β,
        backend, allocator
    )
    A′, pA′, conjA′ = _unwrap_conj(A, pA, false)
    B′, pB′, conjB′ = _unwrap_conj(B, pB, false)
    TC = scalartype(C)
    return _blas_contract!(
        C, A′, pA′, conjA′, B′, pB′, conjB′, pAB,
        _normalize_scalar(TC, α), _normalize_scalar(TC, β), backend, allocator
    )
end

@noinline function _wide_scalar_blas_mul!(
        C, A, pA, conjA::Bool, Anew, B, pB, conjB::Bool, Bnew, ipAB, αn, βn
    )
    Amat = isnothing(Anew) ? (conjA ? permute(adjoint(A), adjointtensorindices(A, pA)) : permute(A, pA)) : Anew
    Bmat = isnothing(Bnew) ? (conjB ? permute(adjoint(B), adjointtensorindices(B, pB)) : permute(B, pB)) : Bnew
    Cmat = permute(C, ipAB)
    return mul!(Cmat, Amat, Bmat, αn, βn)
end

@inline function _generic_blas_contract_with_B!(
        C, Anew, Bnew, pAB, αn, βn, backend, allocator, copyC::Bool, ipAB, ::Type{TC}
    ) where {TC}
    if copyC
        Cnew = @timeit_debug GLOBAL_TIMER "alloc: buffers" TO.tensoralloc_add(TC, C, ipAB, false, Val(true), allocator)
        try
            mul!(Cnew, Anew, Bnew, One(), Zero())
            TO.tensoradd!(C, Cnew, pAB, false, αn, βn, backend, allocator)
        finally
            TO.tensorfree!(Cnew, allocator)
        end
    else
        Cnew = permute(C, ipAB)
        mul!(Cnew, Anew, Bnew, αn, βn)
    end
    return nothing
end

@inline function _generic_blas_contract_with_A!(
        C, Anew, B, pB, conjB::Bool, pAB, αn, βn, backend, allocator,
        copyB::Bool, twistmaskB, copyC::Bool, ipAB, ::Type{TC}
    ) where {TC}
    if copyB
        Bnew = @timeit_debug GLOBAL_TIMER "alloc: buffers" TO.tensoralloc_add(TC, B, pB, conjB, Val(true), allocator)
        try
            permute_twist!(Bnew, B, pB, conjB, twistmaskB, backend, allocator)
            _generic_blas_contract_with_B!(C, Anew, Bnew, pAB, αn, βn, backend, allocator, copyC, ipAB, TC)
        finally
            TO.tensorfree!(Bnew, allocator)
        end
    else
        Bnew = conjB ? permute(adjoint(B), adjointtensorindices(B, pB)) : permute(B, pB)
        _generic_blas_contract_with_B!(C, Anew, Bnew, pAB, αn, βn, backend, allocator, copyC, ipAB, TC)
    end
    return nothing
end

@noinline function _generic_blas_contract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, αn, βn,
        backend, allocator,
        copyA::Bool, twistmaskA, copyB::Bool, twistmaskB, copyC::Bool, ipAB, cp
    )
    TC = scalartype(C)
    try
        if copyA
            Anew = @timeit_debug GLOBAL_TIMER "alloc: buffers" TO.tensoralloc_add(TC, A, pA, conjA, Val(true), allocator)
            try
                permute_twist!(Anew, A, pA, conjA, twistmaskA, backend, allocator)
                _generic_blas_contract_with_A!(
                    C, Anew, B, pB, conjB, pAB, αn, βn, backend, allocator,
                    copyB, twistmaskB, copyC, ipAB, TC
                )
            finally
                TO.tensorfree!(Anew, allocator)
            end
        else
            Anew = conjA ? permute(adjoint(A), adjointtensorindices(A, pA)) : permute(A, pA)
            _generic_blas_contract_with_A!(
                C, Anew, B, pB, conjB, pAB, αn, βn, backend, allocator,
                copyB, twistmaskB, copyC, ipAB, TC
            )
        end
    finally
        TO.allocator_reset!(allocator, cp)
    end
    return C
end

@noinline function _dense_blas_contract_with_B!(
        C, A, pA, conjA::Bool, Anew, dataA, bsA, adjA::Bool,
        B, pB, conjB::Bool, Bnew, dataB, bsB, adjB::Bool,
        pAB, αn, βn, backend, allocator, copyC::Bool, ipAB, ::Type{TC}
    ) where {TC}
    if copyC
        Cnew = @timeit_debug GLOBAL_TIMER "alloc: buffers" TO.tensoralloc_add(TC, C, ipAB, false, Val(true), allocator)
        try
            _dense_block_mul!(
                Cnew.data, blockstructure(space(Cnew)),
                dataA, bsA, adjA,
                dataB, bsB, adjB,
                one(TC), zero(TC)
            )
            TO.tensoradd!(C, Cnew, pAB, false, αn, βn, backend, allocator)
        finally
            TO.tensorfree!(Cnew, allocator)
        end
    elseif _can_convert_scalar(TC, _blasscalar(αn)) && _can_convert_scalar(TC, _blasscalar(βn))
        if C isa AdjointTensorMap
            Cp = parent(C)
            pC_data = (adjointtensorindices(C, ipAB[2]), adjointtensorindices(C, ipAB[1]))
            bsC = pC_data == (codomainind(Cp), domainind(Cp)) ? blockstructure(space(Cp)) : blockstructure(permute(space(Cp), pC_data))
            _dense_block_mul!(
                Cp.data, bsC,
                dataB, bsB, !adjB,
                dataA, bsA, !adjA,
                _to_scalar(TC, _blasscalar(conj(αn))), _to_scalar(TC, _blasscalar(conj(βn)))
            )
        else
            bsC = ipAB == (codomainind(C), domainind(C)) ? blockstructure(space(C)) : blockstructure(permute(space(C), ipAB))
            _dense_block_mul!(
                C.data, bsC,
                dataA, bsA, adjA,
                dataB, bsB, adjB,
                _to_scalar(TC, _blasscalar(αn)), _to_scalar(TC, _blasscalar(βn))
            )
        end
    else
        _wide_scalar_blas_mul!(C, A, pA, conjA, Anew, B, pB, conjB, Bnew, ipAB, αn, βn)
    end
    return nothing
end

function _blas_contract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, αn, βn,
        backend, allocator
    )
    bstyle = BraidingStyle(sectortype(C))
    bstyle isa SymmetricBraiding ||
        throw(SectorMismatch("only tensors with symmetric braiding rules can be contracted; try `@planar` instead"))
    TC = scalartype(C)

    # check which tensors have to be permuted/copied
    copyA = !(_isblascontractable(A, pA, conjA) && scalartype(A) === TC)
    copyB = !(_isblascontractable(B, pB, conjB) && scalartype(B) === TC)

    twistmaskA, twistmaskB = contraction_twistmasks(A, pA, conjA, B, pB, conjB, copyA, copyB)
    copyA |= any(twistmaskA)
    copyB |= any(twistmaskB)

    ipAB = TO.oindABinC(pAB, pA, pB)
    copyC = !TO.isblasdestination(C, ipAB)
    cp = TO.allocator_checkpoint!(allocator)

    if C isa _DenseOrAdjTM && A isa TensorMap && B isa TensorMap
        try
            if copyA
                Anew = @timeit_debug GLOBAL_TIMER "alloc: buffers" TO.tensoralloc_add(TC, A, pA, conjA, Val(true), allocator)
                try
                    permute_twist!(Anew, A, pA, conjA, twistmaskA, backend, allocator)
                    dataA, bsA, adjA = Anew.data, blockstructure(space(Anew)), false
                    if copyB
                        Bnew = @timeit_debug GLOBAL_TIMER "alloc: buffers" TO.tensoralloc_add(TC, B, pB, conjB, Val(true), allocator)
                        try
                            permute_twist!(Bnew, B, pB, conjB, twistmaskB, backend, allocator)
                            _dense_blas_contract_with_B!(
                                C, A, pA, conjA, Anew, dataA, bsA, adjA,
                                B, pB, conjB, Bnew, Bnew.data, blockstructure(space(Bnew)), false,
                                pAB, αn, βn, backend, allocator, copyC, ipAB, TC
                            )
                        finally
                            TO.tensorfree!(Bnew, allocator)
                        end
                    else
                        _dense_blas_contract_with_B!(
                            C, A, pA, conjA, Anew, dataA, bsA, adjA,
                            B, pB, conjB, nothing, B.data, _blas_blockstructure(B, pB, conjB), conjB,
                            pAB, αn, βn, backend, allocator, copyC, ipAB, TC
                        )
                    end
                finally
                    TO.tensorfree!(Anew, allocator)
                end
            elseif copyB
                dataA, bsA, adjA = A.data, _blas_blockstructure(A, pA, conjA), conjA
                Bnew = @timeit_debug GLOBAL_TIMER "alloc: buffers" TO.tensoralloc_add(TC, B, pB, conjB, Val(true), allocator)
                try
                    permute_twist!(Bnew, B, pB, conjB, twistmaskB, backend, allocator)
                    _dense_blas_contract_with_B!(
                        C, A, pA, conjA, nothing, dataA, bsA, adjA,
                        B, pB, conjB, Bnew, Bnew.data, blockstructure(space(Bnew)), false,
                        pAB, αn, βn, backend, allocator, copyC, ipAB, TC
                    )
                finally
                    TO.tensorfree!(Bnew, allocator)
                end
            else
                _dense_blas_contract_with_B!(
                    C, A, pA, conjA, nothing, A.data, _blas_blockstructure(A, pA, conjA), conjA,
                    B, pB, conjB, nothing, B.data, _blas_blockstructure(B, pB, conjB), conjB,
                    pAB, αn, βn, backend, allocator, copyC, ipAB, TC
                )
            end
        finally
            TO.allocator_reset!(allocator, cp)
        end
        return C
    end

    return _generic_blas_contract!(
        C, A, pA, conjA, B, pB, conjB, pAB, αn, βn,
        backend, allocator, copyA, twistmaskA, copyB, twistmaskB, copyC, ipAB, cp
    )
end

# Scalar implementation
#-----------------------
function scalar(t::AbstractTensorMap{T, S, 0, 0}) where {T, S}
    Bs = collect(blocks(t))
    inds = findall(!iszero ∘ last, Bs)
    isempty(inds) && return zero(scalartype(t))
    return only(last(Bs[only(inds)]))
end
