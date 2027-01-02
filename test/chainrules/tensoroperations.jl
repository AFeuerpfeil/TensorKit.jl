using Test, TestExtras
using TensorKit
using TensorKit: type_repr, SectorDict
using TensorOperations
using ChainRulesCore
using VectorInterface: Zero
using ChainRulesTestUtils
using Random
using LinearAlgebra
using Zygote
using MatrixAlgebraKit


# Tests
# -----
spacelist = ad_spacelist(fast_tests)

for V in spacelist
    I = sectortype(eltype(V))
    eltypes = isreal(sectortype(eltype(V))) ? (Float64, ComplexF64) : (ComplexF64,)
    symmetricbraiding = BraidingStyle(sectortype(eltype(V))) isa SymmetricBraiding
    symmetricbraiding || continue
    Istr = type_repr(I)
    println("---------------------------------------")
    println("Auto-diff with symmetry: $Istr")
    println("---------------------------------------")
    @timedtestset "ChainRules for tensor operations with symmetry $Istr" verbose = true begin
        V1, V2, V3, V4, V5 = V

        @timedtestset "scalartype $T" for T in eltypes
            atol = rtol = default_tol(T)

            @timedtestset "tensortrace!" begin
                for _ in 1:5
                    k1 = rand(0:2)
                    k2 = rand(1:2)
                    V1 = map(v -> rand(Bool) ? v' : v, rand(V, k1))
                    V2 = map(v -> rand(Bool) ? v' : v, rand(V, k2))

                    (_p, _q) = randindextuple(k1 + 2 * k2, k1)
                    p = _repartition(_p, rand(0:k1))
                    q = _repartition(_q, k2)
                    ip = _repartition(invperm(linearize((_p, _q))), rand(0:(k1 + 2 * k2)))
                    A = randn(T, permute(prod(V1) ⊗ prod(V2) ← prod(V2), ip))

                    α = randn(T)
                    β = randn(T)
                    for conjA in (false, true)
                        C = randn!(TensorOperations.tensoralloc_add(T, A, p, conjA, Val(false)))
                        test_rrule(tensortrace!, C, A, p, q, conjA, α, β; atol, rtol)
                        test_rrule(tensortrace!, C, A, p, q, conjA, α, Zero() ⊢ NoTangent(); atol, rtol)
                    end
                end
            end

            @timedtestset "tensoradd!" begin
                A = randn(T, V[1] ⊗ V[2] ← V[4] ⊗ V[5])
                α = randn(T)
                β = randn(T)

                # repeat a couple times to get some distribution of arrows
                for _ in 1:5
                    p = randindextuple(numind(A))

                    C1 = randn!(TensorOperations.tensoralloc_add(T, A, p, false, Val(false)))
                    test_rrule(tensoradd!, C1, A, p, false, α, β; atol, rtol)

                    C2 = randn!(TensorOperations.tensoralloc_add(T, A, p, true, Val(false)))
                    test_rrule(tensoradd!, C2, A, p, true, α, β; atol, rtol)
                    test_rrule(tensoradd!, C1, A, p, false, α, Zero() ⊢ NoTangent(); atol, rtol)

                    A = rand(Bool) ? C1 : C2
                end
            end

            @timedtestset "tensorcontract!" begin
                for _ in 1:5
                    d = 0
                    local V1, V2, V3
                    # retry a couple times to make sure there are at least some nonzero elements
                    for _ in 1:10
                        k1 = rand(0:3)
                        k2 = rand(0:2)
                        k3 = rand(0:2)
                        V1 = prod(v -> rand(Bool) ? v' : v, rand(V, k1); init = one(V[1]))
                        V2 = prod(v -> rand(Bool) ? v' : v, rand(V, k2); init = one(V[1]))
                        V3 = prod(v -> rand(Bool) ? v' : v, rand(V, k3); init = one(V[1]))
                        d = min(dim(V1 ← V2), dim(V1' ← V2), dim(V2 ← V3), dim(V2' ← V3))
                        d > 0 && break
                    end
                    ipA = randindextuple(length(V1) + length(V2))
                    pA = _repartition(invperm(linearize(ipA)), length(V1))
                    ipB = randindextuple(length(V2) + length(V3))
                    pB = _repartition(invperm(linearize(ipB)), length(V2))
                    pAB = randindextuple(length(V1) + length(V3))

                    α = randn(T)
                    β = randn(T)
                    V2_conj = prod(conj, V2; init = one(V[1]))

                    for conjA in (false, true), conjB in (false, true)
                        A = randn(T, permute(V1 ← (conjA ? V2_conj : V2), ipA))
                        B = randn(T, permute((conjB ? V2_conj : V2) ← V3, ipB))
                        C = randn!(
                            TensorOperations.tensoralloc_contract(
                                T, A, pA, conjA, B, pB, conjB, pAB, Val(false)
                            )
                        )
                        test_rrule(
                            tensorcontract!, C, A, pA, conjA, B, pB, conjB, pAB, α, β;
                            atol, rtol
                        )
                        test_rrule(
                            tensorcontract!, C, A, pA, conjA, B, pB, conjB, pAB, α,
                            Zero() ⊢ NoTangent(); atol, rtol
                        )
                    end
                end
            end

            @timedtestset "tensorscalar" begin
                A = randn(T, ProductSpace{typeof(V[1]), 0}())
                test_rrule(tensorscalar, A)
            end
        end
    end
end

@testset "tensorcontract! pullback rewinds the allocator" begin
    using .TestSetup: VRepU₁, VRepSU₂, VfRepSU₂
    for V in (VRepU₁, VRepSU₂, VfRepSU₂)
        V1, V2, V3, V4 = V
        A = randn(V1 ⊗ V2 ⊗ V3)
        B = randn(V3' ⊗ V2' ⊗ V4)
        C = randn(V4 ← V1')
        buffer = TensorOperations.BufferAllocator()
        _, pullback = rrule(
            tensorcontract!, C, A, ((1,), (2, 3)), false, B, ((2, 1), (3,)), false,
            ((2,), (1,)), 2.0, 1.0, TensorOperations.DefaultBackend(), buffer
        )
        @test isempty(buffer)
        foreach(unthunk, pullback(randn(space(C))))
        @test isempty(buffer)
        @test buffer.max_offset > 0
    end
end

mutable struct PullbackTrackingAllocator
    inner::TensorOperations.DefaultAllocator
    allocs_out::Int
    allocs_tmp::Int
    frees_out::Int
    frees_tmp::Int
    live_out::Base.IdSet{Any}
    live_tmp::Base.IdSet{Any}
    double_frees::Int
    fail_next_tmp::Bool
end
PullbackTrackingAllocator() = PullbackTrackingAllocator(
    TensorOperations.DefaultAllocator(), 0, 0, 0, 0, Base.IdSet{Any}(), Base.IdSet{Any}(), 0, false
)
function TensorOperations.tensoralloc(
        ::Type{A}, structure, istemp::Val{false}, a::PullbackTrackingAllocator
    ) where {A <: AbstractArray}
    buf = TensorOperations.tensoralloc(A, structure, istemp, a.inner)
    a.allocs_out += 1
    push!(a.live_out, buf)
    return buf
end
function TensorOperations.tensoralloc(
        ::Type{A}, structure, istemp::Val{true}, a::PullbackTrackingAllocator
    ) where {A <: AbstractArray}
    if a.fail_next_tmp
        a.fail_next_tmp = false
        throw(ErrorException("injected tmp alloc failure"))
    end
    buf = TensorOperations.tensoralloc(A, structure, istemp, a.inner)
    a.allocs_tmp += 1
    push!(a.live_tmp, buf)
    return buf
end
function TensorOperations.tensorfree!(buf::AbstractArray, a::PullbackTrackingAllocator)
    if buf in a.live_out
        delete!(a.live_out, buf)
        a.frees_out += 1
    elseif buf in a.live_tmp
        delete!(a.live_tmp, buf)
        a.frees_tmp += 1
    else
        a.double_frees += 1
    end
    return TensorOperations.tensorfree!(buf, a.inner)
end
TensorOperations.allocator_checkpoint!(::PullbackTrackingAllocator) = nothing
TensorOperations.allocator_reset!(::PullbackTrackingAllocator, _) = nothing

@testset "pullback Val(false) buffer lifecycle across projection and errors" begin

    V = U1Space(0 => 2, 1 => 2)
    be = TensorOperations.DefaultBackend()

    # tensoradd!: Float64 A with ComplexF64 ΔC forces projectA to copy -> frees Val(false) _dA
    let A = randn(Float64, V ⊗ V ← V),
        pA = ((1, 3), (2,)),
        C = randn(Float64, permute(space(A), pA)),
        ΔC = randn(ComplexF64, space(C))
        a = PullbackTrackingAllocator()
        _, pb = rrule(tensoradd!, C, A, pA, false, 1.5, 0.5, be, a)
        _, _, dA, _, _, _, _, _ = pb(ΔC)
        res = unthunk(dA)
        @test scalartype(res) === Float64
        @test a.allocs_out == 1 && a.frees_out == 1 && isempty(a.live_out)
        @test a.allocs_tmp == a.frees_tmp && isempty(a.live_tmp) && a.double_frees == 0
    end
    # tensoradd!: matching ComplexF64 A & ΔC returns _dA directly -> stays live (1 live out)
    let A = randn(ComplexF64, V ⊗ V ← V),
        pA = ((1, 3), (2,)),
        C = randn(ComplexF64, permute(space(A), pA)),
        ΔC = randn(ComplexF64, space(C))
        a = PullbackTrackingAllocator()
        _, pb = rrule(tensoradd!, C, A, pA, false, 1.5, 0.5, be, a)
        _, _, dA, _, _, _, _, _ = pb(ΔC)
        _ = unthunk(dA)
        @test a.allocs_out == 1 && a.frees_out == 0 && length(a.live_out) == 1
        @test a.allocs_tmp == a.frees_tmp && isempty(a.live_tmp) && a.double_frees == 0
    end

    # tensorcontract!: Float64 A, B with ComplexF64 ΔC -> frees both Val(false) _dA and _dB
    let A = randn(Float64, V ⊗ V ⊗ V),
        B = randn(Float64, V' ⊗ V' ⊗ V),
        pA = ((1,), (2, 3)),
        pB = ((2, 1), (3,)),
        pAB = ((2,), (1,)),
        C = randn(Float64, V ← V'),
        ΔC = randn(ComplexF64, space(C))
        a = PullbackTrackingAllocator()
        _, pb = rrule(tensorcontract!, C, A, pA, false, B, pB, false, pAB, 1.5, 0.5, be, a)
        _, _, dA, _, _, dB, _, _, _, _, _, _ = pb(ΔC)
        resA, resB = unthunk(dA), unthunk(dB)
        @test scalartype(resA) === Float64 && scalartype(resB) === Float64
        @test a.allocs_out == 2 && a.frees_out == 2 && isempty(a.live_out)
        @test a.allocs_tmp == a.frees_tmp && isempty(a.live_tmp) && a.double_frees == 0

        # Exception during pullback temp alloc still frees Val(false) _dA / _dB
        a2 = PullbackTrackingAllocator()
        _, pb2 = rrule(tensorcontract!, C, A, pA, false, B, pB, false, pAB, 1.5, 0.5, be, a2)
        _, _, dA2, _, _, dB2, _, _, _, _, _, _ = pb2(ΔC)
        a2.fail_next_tmp = true
        @test_throws ErrorException unthunk(dA2)
        @test a2.allocs_out == 1 && a2.frees_out == 1 && isempty(a2.live_out)
        @test a2.allocs_tmp == a2.frees_tmp && isempty(a2.live_tmp) && a2.double_frees == 0
        a2.fail_next_tmp = true
        @test_throws ErrorException unthunk(dB2)
        @test a2.allocs_out == 2 && a2.frees_out == 2 && isempty(a2.live_out)
        @test a2.allocs_tmp == a2.frees_tmp && isempty(a2.live_tmp) && a2.double_frees == 0
    end
    # tensorcontract!: matching ComplexF64 A, B & ΔC returns _dA, _dB directly -> stay live
    let A = randn(ComplexF64, V ⊗ V ⊗ V),
        B = randn(ComplexF64, V' ⊗ V' ⊗ V),
        pA = ((1,), (2, 3)),
        pB = ((2, 1), (3,)),
        pAB = ((2,), (1,)),
        C = randn(ComplexF64, V ← V'),
        ΔC = randn(ComplexF64, space(C))
        a = PullbackTrackingAllocator()
        _, pb = rrule(tensorcontract!, C, A, pA, false, B, pB, false, pAB, 1.5, 0.5, be, a)
        _, _, dA, _, _, dB, _, _, _, _, _, _ = pb(ΔC)
        _, _ = unthunk(dA), unthunk(dB)
        @test a.allocs_out == 2 && a.frees_out == 0 && length(a.live_out) == 2
        @test a.allocs_tmp == a.frees_tmp && isempty(a.live_tmp) && a.double_frees == 0
    end

    # tensortrace!: Float64 A with ComplexF64 ΔC -> frees Val(false) dA′; also exception path
    let A = randn(Float64, V ⊗ V ← V ⊗ V),
        p = ((1,), (3,)),
        q = ((2,), (4,)),
        C = randn(Float64, V ← V),
        ΔC = randn(ComplexF64, space(C))
        a = PullbackTrackingAllocator()
        _, pb = rrule(tensortrace!, C, A, p, q, false, 1.5, 0.5, be, a)
        _, _, dA, _, _, _, _, _, _ = pb(ΔC)
        res = unthunk(dA)
        @test scalartype(res) === Float64
        @test a.allocs_out == 1 && a.frees_out == 1 && isempty(a.live_out)
        @test a.allocs_tmp >= 1 && a.allocs_tmp == a.frees_tmp && isempty(a.live_tmp)
        @test a.double_frees == 0

        a2 = PullbackTrackingAllocator()
        _, pb2 = rrule(tensortrace!, C, A, p, q, false, 1.5, 0.5, be, a2)
        _, _, dA2, _, _, _, _, _, _ = pb2(ΔC)
        a2.fail_next_tmp = true
        @test_throws ErrorException unthunk(dA2)
        @test a2.allocs_out == 1 && a2.frees_out == 1 && isempty(a2.live_out)
        @test a2.allocs_tmp == a2.frees_tmp && isempty(a2.live_tmp) && a2.double_frees == 0
    end
    # tensortrace!: matching ComplexF64 A & ΔC returns dA′ directly -> stays live
    let A = randn(ComplexF64, V ⊗ V ← V ⊗ V),
        p = ((1,), (3,)),
        q = ((2,), (4,)),
        C = randn(ComplexF64, V ← V),
        ΔC = randn(ComplexF64, space(C))
        a = PullbackTrackingAllocator()
        _, pb = rrule(tensortrace!, C, A, p, q, false, 1.5, 0.5, be, a)
        _, _, dA, _, _, _, _, _, _ = pb(ΔC)
        _ = unthunk(dA)
        @test a.allocs_out == 1 && a.frees_out == 0 && length(a.live_out) == 1
        @test a.allocs_tmp >= 1 && a.allocs_tmp == a.frees_tmp && isempty(a.live_tmp)
        @test a.double_frees == 0
    end
end

# https://github.com/quantumkithub/TensorKit.jl/issues/209
@testset "Issue #209" begin
    function f(T, D)
        @tensor T[1, 4, 1, 3] * D[3, 4]
    end
    V = Z2Space(2, 2)
    D = DiagonalTensorMap(randn(4), V)
    T = randn(V ⊗ V ← V ⊗ V)
    g1, = Zygote.gradient(f, T, D)
    g2, = Zygote.gradient(f, T, TensorMap(D))
    @test g1 ≈ g2
end
