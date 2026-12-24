using CUDA, CUDA.cuRAND
using Test, TestExtras
using TensorKit
using TensorKit: AdjointTensorMap, planartrace!
using TensorOperations: TensorOperations as TO, @tensor

struct CUDAInjectedAllocError <: Exception
    n::Int
end

mutable struct CUDATrackingAllocator{Inner}
    inner::Inner
    allocs::Int
    frees::Int
    live::IdSet{Any}
    double_frees::Int
    checkpoints::Int
    resets::Int
    fail_on::Int
end
function CUDATrackingAllocator(inner = TO.CUDABufferAllocator(); fail_on::Int = 0)
    return CUDATrackingAllocator{typeof(inner)}(inner, 0, 0, IdSet{Any}(), 0, 0, 0, fail_on)
end
function reset_counts!(a::CUDATrackingAllocator; fail_on::Int = 0)
    a.allocs = 0
    a.frees = 0
    empty!(a.live)
    a.double_frees = 0
    a.checkpoints = 0
    a.resets = 0
    a.fail_on = fail_on
    return a
end
function is_balanced(a::CUDATrackingAllocator)
    return a.allocs == a.frees && isempty(a.live) && a.double_frees == 0 &&
        a.checkpoints == a.resets
end

function TO.tensoralloc(
        ::Type{A}, structure, istemp::Val{true}, alloc::CUDATrackingAllocator
    ) where {A <: AbstractArray}
    if alloc.fail_on > 0 && alloc.allocs + 1 == alloc.fail_on
        throw(CUDAInjectedAllocError(alloc.allocs + 1))
    end
    buf = TO.tensoralloc(A, structure, istemp, alloc.inner)
    alloc.allocs += 1
    push!(alloc.live, buf)
    return buf
end
function TO.tensoralloc(
        ::Type{A}, structure, istemp::Val{false}, alloc::CUDATrackingAllocator
    ) where {A <: AbstractArray}
    return TO.tensoralloc(A, structure, istemp, alloc.inner)
end
function TO.tensorfree!(buf::AbstractArray, alloc::CUDATrackingAllocator)
    alloc.frees += 1
    if buf in alloc.live
        delete!(alloc.live, buf)
    else
        alloc.double_frees += 1
    end
    return TO.tensorfree!(buf, alloc.inner)
end
function TO.allocator_checkpoint!(alloc::CUDATrackingAllocator)
    alloc.checkpoints += 1
    return TO.allocator_checkpoint!(alloc.inner)
end
function TO.allocator_reset!(alloc::CUDATrackingAllocator, cp)
    alloc.resets += 1
    return TO.allocator_reset!(alloc.inner, cp)
end

@timedtestset "CUDA allocator balance, exception safety, and AdjointTensorMap" begin
    using .TestSetup: VRepU₁, VfRepSU₂, Vfib

    # Contraction (`_blas_contract!`) with CUDABufferAllocator (copyA, copyB, copyC all true)
    for V in (VRepU₁, VfRepSU₂)
        V1, V2, V3, V4, V5 = V
        A = cuRAND.randn(Float64, V1 ⊗ V3 ⊗ V2)
        B = cuRAND.randn(Float64, V4 ⊗ V3' ⊗ V5)
        @tensor Cref[a e; b d] := A[a c b] * B[d c e]
        C = similar(Cref)
        pA, pB, pAB = ((1, 3), (2,)), ((2,), (1, 3)), ((1, 4), (2, 3))

        buf = TO.CUDABufferAllocator()
        alloc = CUDATrackingAllocator(buf)
        TO.tensorcontract!(
            C, A, pA, false, B, pB, false, pAB,
            1.0, 0.0, TO.DefaultBackend(), alloc
        )
        @test C ≈ Cref
        total = alloc.allocs
        @test total >= 3
        @test is_balanced(alloc)
        @test isempty(buf)

        for k in 1:total
            reset_counts!(alloc; fail_on = k)
            @test_throws CUDAInjectedAllocError TO.tensorcontract!(
                C, A, pA, false, B, pB, false, pAB,
                1.0, 0.0, TO.DefaultBackend(), alloc
            )
            @test alloc.allocs == k - 1
            @test is_balanced(alloc)
            @test isempty(buf)
        end
    end

    # GPU `trace_transform_kernel!` (TensorKitGPUArraysExt)
    V1, V2, V3 = Vfib[1], Vfib[2], Vfib[3]
    t = cuRAND.randn(ComplexF64, V1 ⊗ V2 ⊗ V3 ← V1 ⊗ V2 ⊗ V3)
    C = CUDA.zeros(ComplexF64, V2 ← V2)
    buf = TO.CUDABufferAllocator()
    alloc = CUDATrackingAllocator(buf)
    planartrace!(C, t, ((2,), (5,)), ((1, 3), (4, 6)), 1.0, 0.0, TO.DefaultBackend(), alloc)
    total = alloc.allocs
    @test total >= 1
    @test is_balanced(alloc)
    @test isempty(buf)

    for k in 1:total
        reset_counts!(alloc; fail_on = k)
        @test_throws CUDAInjectedAllocError planartrace!(
            C, t, ((2,), (5,)), ((1, 3), (4, 6)), 1.0, 0.0, TO.DefaultBackend(), alloc
        )
        @test alloc.allocs == k - 1
        @test is_balanced(alloc)
        @test isempty(buf)
    end

    # AdjointTensorMap `tensorfree!` forwards to parent CuTensorMap storage
    V1, V2, V3 = VRepU₁[1], VRepU₁[2], VRepU₁[3]
    alloc = CUDATrackingAllocator(TO.CUDAAllocator{CUDA.DeviceMemory, CUDA.DeviceMemory, CUDA.DeviceMemory}())
    TT = TensorMap{Float64, spacetype(V1), 2, 1, CuVector{Float64, CUDA.DeviceMemory}}
    tg = TO.tensoralloc(TT, V1 ⊗ V2 ← V3, Val(true), alloc)
    @test adjoint(tg) isa AdjointTensorMap
    @test TO.tensorfree!(adjoint(tg), alloc) === nothing
    @test alloc.allocs == 1
    @test is_balanced(alloc)
end
