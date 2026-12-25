using CUDA, CUDA.cuRAND
using Test, TestExtras
using TensorKit
using TensorKit: AdjointTensorMap, planartrace!
using MatrixAlgebraKit: is_left_isometric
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
    V = U1Space(0 => 20, 1 => 20, -1 => 20, 2 => 15, -2 => 15)
    W = V ⊗ V ← V ⊗ V
    cu_alloc = TO.CUDAAllocator{CUDA.DeviceMemory, CUDA.DeviceMemory, CUDA.DeviceMemory}()

    function _fresh_cu_tm(Wspace = W, ::Type{T} = ComplexF64) where {T}
        return TensorMap(CUDA.randn(T, dim(Wspace)), Wspace)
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

    function _assert_eager_free_after(op!; Wspace = W)
        t = _fresh_cu_tm(Wspace)
        t2 = _fresh_cu_tm(Wspace)
        t3 = _fresh_cu_tm(Wspace)
        CUDA.synchronize()
        sz = sizeof(t.data)
        @test t.data.data.rc.count[] == 1
        @test t2.data.data.rc.count[] == 1
        @test t3.data.data.rc.count[] == 1

        op!(t, t2, t3)
        CUDA.synchronize()
        @test t.data.data.rc.count[] == 1
        @test t2.data.data.rc.count[] == 1
        @test t3.data.data.rc.count[] == 1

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

    # TensorKit internal operations (no GC) on U1Space
    _assert_eager_free_after((t, t2, t3) -> cuRAND.randn!(t))
    _assert_eager_free_after((t, t2, t3) -> mul!(t3, t, t2))
    _assert_eager_free_after((t, t2, t3) -> mul!(t3, t', t2))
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
    # Factorizations with SectorVector outputs (svd_vals, eigh_vals, eig_vals, svd_compact, svd_full)
    _assert_eager_free_after((t, t2, t3) -> begin
        S = svd_vals(t)
        @test S.data.data.rc.count[] == 1
        TO.tensorfree!(S.data, cu_alloc)
        U, Sd, Vh = svd_compact(t)
        @test U.data.data.rc.count[] == 1
        @test Sd.data.data.rc.count[] == 1
        @test Vh.data.data.rc.count[] == 1
        TO.tensorfree!(U, cu_alloc); TO.tensorfree!(Sd, cu_alloc); TO.tensorfree!(Vh, cu_alloc)
        # Hermitian eigh_vals + general eig_vals
        H = t + t'
        ev = eigh_vals(H)
        @test ev.data.data.rc.count[] == 1
        TO.tensorfree!(ev.data, cu_alloc)
        TO.tensorfree!(H, cu_alloc)
    end)

    # Non-abelian SU2Space and FermionParity
    Vsu2 = SU2Space(0 => 8, 1 // 2 => 8, 1 => 6)
    _assert_eager_free_after((t, t2, t3) -> (norm(t); dot(t, t2); mul!(t3, t, t2)); Wspace = Vsu2 ⊗ Vsu2 ← Vsu2 ⊗ Vsu2)
    Vf = Vect[FermionParity](0 => 20, 1 => 20)
    _assert_eager_free_after((t, t2, t3) -> (norm(t); dot(t, t2); mul!(t3, t, t2)); Wspace = Vf ⊗ Vf ← Vf ⊗ Vf)

    # DiagonalTensorMap: constructor from CuTensorMap, lmul!, rmul!, norm, truncate_* with various index types
    let
        Vd = U1Space(0 => 64, 1 => 64, -1 => 64)
        tm = _fresh_cu_tm(Vd ← Vd)
        d = DiagonalTensorMap(tm)
        @test tm.data.data.rc.count[] == 1
        @test d.data.data.rc.count[] == 1
        lmul!(d, tm)
        rmul!(tm, d)
        norm(d)
        @test tm.data.data.rc.count[] == 1
        @test d.data.data.rc.count[] == 1

        # truncate_domain!, truncate_codomain!, truncate_diagonal! with UnitRange, Vector{Int}, BitVector, StepRange, Colon
        for mk_ind in (
            n -> 1:div(n, 2),
            n -> collect(1:2:n),
            n -> BitVector([isodd(i) for i in 1:n]),
            n -> 1:2:n,
            n -> Colon(),
        )
            inds = TensorKit.SectorDict(c => mk_ind(blockdim(Vd, c)) for c in blocksectors(Vd))
            Vtrunc = U1Space(c => (inds[c] isa Colon ? blockdim(Vd, c) : (inds[c] isa BitVector ? count(inds[c]) : length(inds[c]))) for c in blocksectors(Vd))
            tdst_dom = _fresh_cu_tm(Vd ← Vtrunc)
            TensorKit.Factorizations.truncate_domain!(tdst_dom, tm, inds)
            @test tm.data.data.rc.count[] == 1
            @test tdst_dom.data.data.rc.count[] == 1
            TO.tensorfree!(tdst_dom, cu_alloc)

            tdst_cod = _fresh_cu_tm(Vtrunc ← Vd)
            TensorKit.Factorizations.truncate_codomain!(tdst_cod, tm, inds)
            @test tm.data.data.rc.count[] == 1
            @test tdst_cod.data.data.rc.count[] == 1
            TO.tensorfree!(tdst_cod, cu_alloc)

            ddst = DiagonalTensorMap(CUDA.zeros(ComplexF64, dim(Vtrunc)), Vtrunc)
            TensorKit.Factorizations.truncate_diagonal!(ddst, d, inds)
            @test d.data.data.rc.count[] == 1
            @test ddst.data.data.rc.count[] == 1
            TO.tensorfree!(ddst, cu_alloc)
        end

        CUDA.synchronize()
        sz_d = sizeof(d.data)
        u0 = CUDA.used_memory()
        TO.tensorfree!(d, cu_alloc)
        CUDA.synchronize()
        u1 = CUDA.used_memory()
        @test d.data.data.freed
        @test d.data.data.rc.count[] == 0
        @test Int64(u0) - Int64(u1) >= sz_d
        TO.tensorfree!(tm, cu_alloc)
    end

    # Public `block(t, c)` retains safe owning semantics (unchanged public API)
    let
        t = _fresh_cu_tm()
        @test t.data.data.rc.count[] == 1
        b = block(t, U1Irrep(0))
        @test t.data.data.rc.count[] >= 2
        TO.tensorfree!(t, cu_alloc)
        @test t.data.data.freed
        # Parent buffer stays live while `b` is still held
        @test t.data.data.rc.count[] >= 1
        @test !isempty(Array(b))
    end
end
