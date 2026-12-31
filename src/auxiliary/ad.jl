# in-place multiplication and accumulation which might project to (real)
# TODO: this could probably be done without allocating
function project_mul!(C, A, B, α, β = One())
    TC = TO.promote_contract(scalartype(A), scalartype(B), scalartype(α))
    return if !(TC <: Real) && scalartype(C) <: Real
        add!(C, real(mul!(zerovector(C, TC), A, B, α)))
    else
        mul!(C, A, B, α, β)
    end
end
function project_contract!(C, A, pA, conjA, B, pB, conjB, pAB, α, backend, allocator)
    TA = promote_permute(A)
    TB = promote_permute(B)
    TC = TO.promote_contract(TA, TB, scalartype(α))

    return if scalartype(C) <: Real && !(TC <: Real)
        add!(C, real(TO.tensorcontract!(zerovector(C, TC), A, pA, conjA, B, pB, conjB, pAB, α, Zero(), backend, allocator)))
    else
        TO.tensorcontract!(C, A, pA, conjA, B, pB, conjB, pAB, α, One(), backend, allocator)
    end
end

# Pullback temporaries follow the TensorOperations allocator contract: `f(tmp)` runs on
# `tmp = tensoralloc_add(TC, A, pA, conjA, Val(true), allocator)`, which is freed afterwards.
function _with_pullback_temp(f::F, ::Type{TC}, A, pA, conjA, allocator) where {F, TC}
    cp = TO.allocator_checkpoint!(allocator)
    try
        tmp = TO.tensoralloc_add(TC, A, pA, conjA, Val(true), allocator)
        try
            return f(tmp)
        finally
            TO.tensorfree!(tmp, allocator)
        end
    finally
        TO.allocator_reset!(allocator, cp)
    end
end
# trailing `(backend, allocator)` arguments of the rules, which may also be omitted
_pullback_allocator(ba::Tuple{Any, Any}) = ba[2]
_pullback_allocator(::Tuple) = TO.DefaultAllocator()

_pullback_dα(α, ΔC, A) = TO.project_scalar(α, inner(A, ΔC))
_pullback_dβ(β, ΔC, C) = TO.project_scalar(β, inner(C, ΔC))
