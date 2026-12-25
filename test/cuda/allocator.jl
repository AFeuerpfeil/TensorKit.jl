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

@timedtestset "CUDA blockview refcount hygiene and eager free without GC" begin
    V = U1Space(0 => 64, 1 => 64, -1 => 64, 2 => 32, -2 => 32)
    W = V ⊗ V ← V ⊗ V
    cu_alloc = TO.CUDAAllocator{CUDA.DeviceMemory, CUDA.DeviceMemory, CUDA.DeviceMemory}()

    function _fresh_cu_tm()
        return TensorMap(CUDA.randn(ComplexF64, dim(W)), W)
    end

    # Warmup so cuBLAS/cuTENSOR/kernels are compiled before measuring used_memory
    let
        tw1 = _fresh_cu_tm()
        tw2 = _fresh_cu_tm()
        tw3 = _fresh_cu_tm()
        mul!(tw3, tw1, tw2)
        @tensor tw4[a b; e f] := tw1[a b; c d] * tw2[c d; e f]
        CUDA.synchronize()
        TO.tensorfree!(tw1, cu_alloc)
        TO.tensorfree!(tw2, cu_alloc)
        TO.tensorfree!(tw3, cu_alloc)
        TO.tensorfree!(tw4, cu_alloc)
        GC.gc(true); CUDA.reclaim()
    end

    function _assert_eager_free_after(op!)
        t = _fresh_cu_tm()
        t2 = _fresh_cu_tm()
        t3 = _fresh_cu_tm()
        CUDA.synchronize()
        sz = sizeof(t.data)
        @test t.data.data.rc.count[] == 1

        op!(t, t2, t3)
        CUDA.synchronize()
        @test t.data.data.rc.count[] == 1

        used_before = CUDA.used_memory()
        TO.tensorfree!(t, cu_alloc)
        CUDA.synchronize()
        used_after = CUDA.used_memory()

        @test t.data.data.freed
        @test t.data.data.rc.count[] == 0
        @test Int64(used_before) - Int64(used_after) >= sz

        TO.tensorfree!(t2, cu_alloc)
        TO.tensorfree!(t3, cu_alloc)
        return nothing
    end

    # Internal `_foreachblock` and `_blockview` + `_release_blockview!` keep rc == 1
    _assert_eager_free_after((t, t2, t3) -> begin
        TensorKit._foreachblock(t, t2, t3) do _, (b1, b2, b3)
            mul!(b3, b1, b2)
        end
    end)
    _assert_eager_free_after((t, t2, t3) -> begin
        for c in blocksectors(t)
            b = TensorKit._blockview(t, c)
            try
                fill!(b, one(ComplexF64))
            finally
                TensorKit._release_blockview!(b)
            end
        end
    end)

    # TensorKit internal operations (no GC)
    _assert_eager_free_after((t, t2, t3) -> cuRAND.randn!(t))
    _assert_eager_free_after((t, t2, t3) -> mul!(t3, t, t2))
    _assert_eager_free_after((t, t2, t3) -> add!(t2, t))
    _assert_eager_free_after((t, t2, t3) -> scale!(t, 2.0))
    _assert_eager_free_after((t, t2, t3) -> copy!(t2, t))
    _assert_eager_free_after((t, t2, t3) -> adjoint!(t2, t))
    _assert_eager_free_after((t, t2, t3) -> begin
        @tensor out[a b; e f] := t[a b; c d] * t2[c d; e f]
        TO.tensorfree!(out, cu_alloc)
    end)
    _assert_eager_free_after((t, t2, t3) -> begin
        p = permute(t, ((1, 3), (2, 4)))
        TO.tensorfree!(p, cu_alloc)
    end)
    _assert_eager_free_after((t, t2, t3) -> (norm(t); dot(t, t2); tr(t)))
    _assert_eager_free_after((t, t2, t3) -> (ishermitian(t); is_left_isometric(t)))
    _assert_eager_free_after((t, t2, t3) -> begin
        Q, R = left_orth(t)
        TO.tensorfree!(Q, cu_alloc)
        TO.tensorfree!(R, cu_alloc)
    end)

    # DiagonalTensorMap internal ops keep rc == 1
    let
        Vd = U1Space(0 => 50000, 1 => 50000, -1 => 50000)
        d = DiagonalTensorMap(CUDA.randn(ComplexF64, 150000), Vd)
        CUDA.synchronize()
        sz = sizeof(d.data)
        @test d.data.data.rc.count[] == 1
        TensorKit._foreachblock(d) do _, (b,)
            fill!(b.diag, one(ComplexF64))
        end
        norm(d)
        CUDA.synchronize()
        @test d.data.data.rc.count[] == 1
        u0 = CUDA.used_memory()
        TO.tensorfree!(d, cu_alloc)
        CUDA.synchronize()
        u1 = CUDA.used_memory()
        @test d.data.data.freed
        @test d.data.data.rc.count[] == 0
        @test Int64(u0) - Int64(u1) >= sz
    end

    # Public `block(t, c)` retains safe owning semantics (only +1 refcount, not +2)
    let
        t = _fresh_cu_tm()
        @test t.data.data.rc.count[] == 1
        b = block(t, U1Irrep(0))
        @test t.data.data.rc.count[] == 2
        TensorKit._release_blockview!(b)
        @test t.data.data.rc.count[] == 1
        TO.tensorfree!(t, cu_alloc)
        @test t.data.data.freed
        @test t.data.data.rc.count[] == 0
    end
end
