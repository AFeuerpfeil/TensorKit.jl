using CUDA, CUDA.cuRAND
using Test, TestExtras
using TensorKit
using LinearAlgebra: LinearAlgebra
using TensorKit: AdjointTensorMap, planartrace!
using MatrixAlgebraKit: MatrixAlgebraKit, is_left_isometric
using TensorOperations: TensorOperations as TO, @tensor

struct _CUDANonReleasableTensorMap{T, S <: IndexSpace, I <: Sector, M <: AbstractMatrix{T}} <: AbstractTensorMap{T, S, 1, 1}
    V::TensorMapSpace{S, 1, 1}
    blks::TensorKit.SectorDict{I, M}
end
TensorKit.space(t::_CUDANonReleasableTensorMap) = t.V
TensorKit.block(t::_CUDANonReleasableTensorMap, c::Sector) = t.blks[c]
TensorKit.blocksectors(t::_CUDANonReleasableTensorMap) = keys(t.blks)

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

@timedtestset "TensorKitCUDAExt compat shim layout validation" begin
    ext = Base.get_extension(TensorKit, :TensorKitCUDAExt)
    @test ext !== nothing
    a = CUDA.zeros(Float32, 8)
    v = view(a, 1:4)
    v_off = view(a, 3:6)
    @test hasfield(typeof(a), :data)
    @test hasfield(typeof(a), :offset)
    @test hasfield(typeof(a), :maxsize)
    d = getfield(a, :data)
    @test hasfield(typeof(d), :freed)
    @test hasfield(typeof(d), :rc)
    rc = getfield(d, :rc)
    @test hasfield(typeof(rc), :count)
    @test hasfield(typeof(d[]), :mem)
    @test ext._cu_offset(a) == 0
    @test ext._cu_offset(v_off) == 2 * sizeof(Float32)
    @test ext._cu_maxsize(a) == sizeof(a)
    @test ext._cu_remaining_bytes(v_off) == 6 * sizeof(Float32)
    @test !ext._cu_is_freed(a)
    @test ext._cu_refcount(a) == 3
    @test !ext._cu_is_owned_fullspan(a)
    @test ext._cu_is_derived_view(v)
    @test ext._cu_is_derived_view(v_off)
    @test ext._cu_raw_ptr(a) == pointer(a)
    @test ext._cu_raw_ptr(v_off) == pointer(v_off)
    @test ext._cu_ctx_isvalid(CUDA.context())
    @test ext._cu_stream_isvalid(CUDA.stream())
    r = CUDA.CuRef{Float32}(1.0f0)
    @test hasfield(typeof(r), :buf)
    @test hasfield(typeof(getfield(r, :buf)), :mem)
    @test ext._cu_raw_ptr(r) isa CuPtr{Float32}
    # CUDA 6.6.0 does not define `CUDA.unsafe_free!(::CuRefValue)`; compat helper frees safely.
    @test ext._safe_unsafe_free!(r) === nothing
    CUDA.unsafe_free!(v)
    CUDA.unsafe_free!(v_off)
    @test ext._cu_is_owned_fullspan(a)
    CUDA.unsafe_free!(a)
    @test ext._cu_is_freed(a)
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

    # Mismatched sector supports on GPU: left_null / right_null (notrunc) & truncate_diagonal! subset
    let
        A = _fresh_cu_tm(U1Space(0 => 2, 1 => 3) ← U1Space(0 => 1))
        N = left_null(A; alg = :svd)
        @test isisometric(N)
        @test norm(N' * A) ≈ 0 atol = 100 * eps(norm(A))
        @test A.data.data.rc.count[] == 1
        @test N.data.data.rc.count[] == 1
        TO.tensorfree!(N, cu_alloc)

        N_nt = left_null(A; alg = :svd, trunc = notrunc())
        @test isisometric(N_nt)
        @test norm(N_nt' * A) ≈ 0 atol = 100 * eps(norm(A))
        @test collect(blocksectors(N_nt)) == [U1Irrep(0)]
        @test A.data.data.rc.count[] == 1
        @test N_nt.data.data.rc.count[] == 1
        TO.tensorfree!(N_nt, cu_alloc)

        # TruncationStrategy path (TK-07): exercises `_extend_singular_values` + eager free
        N_tr = left_null(A; alg = :svd, trunc = trunctol(; atol = 1e-6, keep_below = true))
        @test isisometric(N_tr)
        @test norm(N_tr' * A) ≈ 0 atol = 1e-5 * max(norm(A), 1.0)
        @test A.data.data.rc.count[] == 1
        @test N_tr.data.data.rc.count[] == 1
        TO.tensorfree!(N_tr, cu_alloc)
        TO.tensorfree!(A, cu_alloc)

        B = _fresh_cu_tm(U1Space(0 => 1) ← U1Space(0 => 2, 1 => 3))
        Nᴴ = right_null(B; alg = :svd)
        @test isisometric(Nᴴ; side = :right)
        @test norm(B * Nᴴ') ≈ 0 atol = 100 * eps(norm(B))
        @test B.data.data.rc.count[] == 1
        @test Nᴴ.data.data.rc.count[] == 1
        TO.tensorfree!(Nᴴ, cu_alloc)

        Nᴴ_nt = right_null(B; alg = :svd, trunc = notrunc())
        @test isisometric(Nᴴ_nt; side = :right)
        @test norm(B * Nᴴ_nt') ≈ 0 atol = 100 * eps(norm(B))
        @test collect(blocksectors(Nᴴ_nt)) == [U1Irrep(0)]
        @test B.data.data.rc.count[] == 1
        @test Nᴴ_nt.data.data.rc.count[] == 1
        TO.tensorfree!(Nᴴ_nt, cu_alloc)

        Nᴴ_tr = right_null(B; alg = :svd, trunc = trunctol(; atol = 1e-6, keep_below = true))
        @test isisometric(Nᴴ_tr; side = :right)
        @test norm(B * Nᴴ_tr') ≈ 0 atol = 1e-5 * max(norm(B), 1.0)
        @test B.data.data.rc.count[] == 1
        @test Nᴴ_tr.data.data.rc.count[] == 1
        TO.tensorfree!(Nᴴ_tr, cu_alloc)
        TO.tensorfree!(B, cu_alloc)

        V1 = U1Space(0 => 4, 1 => 3)
        V2 = U1Space(0 => 2)
        Dsrc = DiagonalTensorMap(CUDA.randn(ComplexF64, dim(V1)), V1)
        Ddst = DiagonalTensorMap(CUDA.zeros(ComplexF64, dim(V2)), V2)
        inds_d = TensorKit.SectorDict(U1Irrep(0) => 1:2)
        TensorKit.Factorizations.truncate_diagonal!(Ddst, Dsrc, inds_d)
        @test Dsrc.data.data.rc.count[] == 1
        @test Ddst.data.data.rc.count[] == 1
        TO.tensorfree!(Ddst, cu_alloc)
        TO.tensorfree!(Dsrc, cu_alloc)
    end

    # Custom non-releasable AbstractTensorMap holding owned CuMatrix blocks:
    # internal loops must NOT release owned GPU storage via the generic _blockview fallback.
    let
        Vc = U1Space(0 => 4, 1 => 3)
        b0 = CUDA.randn(ComplexF64, 4, 4)
        b1 = CUDA.randn(ComplexF64, 3, 3)
        w = _CUDANonReleasableTensorMap(
            Vc ← Vc, TensorKit.SectorDict(U1Irrep(0) => b0, U1Irrep(1) => b1)
        )
        @test TensorKit._blockview_releasable(w) === false
        @test TensorKit._blockview_releasable(w') === false
        @test b0.data.rc.count[] == 1
        @test b1.data.rc.count[] == 1

        TensorKit._foreachblock(w) do _, (b,)
            @test b === b0 || b === b1
        end
        TensorKit._foreachblock(w, w) do _, (ba, bb)
            @test ba === bb
        end
        @test isfinite(norm(w))
        @test isfinite(abs(tr(w)))
        @test isfinite(abs(inner(w, w)))
        @test isfinite(norm(w'))
        @test !b0.data.freed && b0.data.rc.count[] == 1
        @test !b1.data.freed && b1.data.rc.count[] == 1

        tdst = _fresh_cu_tm(Vc ← U1Space(0 => 2))
        TensorKit.Factorizations.truncate_domain!(tdst, w, TensorKit.SectorDict(U1Irrep(0) => 1:2))
        @test !b0.data.freed && b0.data.rc.count[] == 1
        @test !b1.data.freed && b1.data.rc.count[] == 1
        @test tdst.data.data.rc.count[] == 1
        TO.tensorfree!(tdst, cu_alloc)
        CUDA.unsafe_free!(b0)
        CUDA.unsafe_free!(b1)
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

@timedtestset "CUDAAllocator memory model on 3-param CuVector (TK-02)" begin
    V = ℂ^2
    alloc_uu = TO.CUDAAllocator{CUDA.UnifiedMemory, CUDA.DeviceMemory, CUDA.UnifiedMemory}()
    alloc_ud = TO.CUDAAllocator{CUDA.UnifiedMemory, CUDA.DeviceMemory, CUDA.DeviceMemory}()
    TT = TensorMap{Float64, ComplexSpace, 2, 1, CuVector{Float64, CUDA.DeviceMemory}}

    t_temp_u = TO.tensoralloc(TT, V ⊗ V ← V, Val(true), alloc_uu)
    @test t_temp_u.data isa CuVector{Float64, CUDA.UnifiedMemory}
    TO.tensorfree!(t_temp_u, alloc_uu)

    t_temp_d = TO.tensoralloc(TT, V ⊗ V ← V, Val(true), alloc_ud)
    @test t_temp_d.data isa CuVector{Float64, CUDA.DeviceMemory}
    TO.tensorfree!(t_temp_d, alloc_ud)

    t_out_u = TO.tensoralloc(TT, V ⊗ V ← V, Val(false), alloc_ud)
    @test t_out_u.data isa CuVector{Float64, CUDA.UnifiedMemory}
    TO.tensorfree!(t_out_u, alloc_ud)

    DT = DiagonalTensorMap{Float64, ComplexSpace, CuVector{Float64, CUDA.DeviceMemory}}
    d_temp_u = TO.tensoralloc(DT, V ← V, Val(true), alloc_uu)
    @test d_temp_u.data isa CuVector{Float64, CUDA.UnifiedMemory}
    TO.tensorfree!(d_temp_u, alloc_uu)
end

@timedtestset "CUDA SectorVector inner/norm & DiagonalTensorMap permute/transpose refcounts (TK-11/TK-12)" begin
    cu_alloc = TO.CUDAAllocator{CUDA.DeviceMemory, CUDA.DeviceMemory, CUDA.DeviceMemory}()
    Vsu = Vect[SU2Irrep](0 => 2, 1 // 2 => 3, 1 => 2)
    v1 = TensorKit.SectorVector(CUDA.randn(ComplexF64, reduceddim(Vsu)), TensorKit.diagonalblockstructure(Vsu ← Vsu))
    v2 = TensorKit.SectorVector(CUDA.randn(ComplexF64, reduceddim(Vsu)), TensorKit.diagonalblockstructure(Vsu ← Vsu))
    @test v1.data.data.rc.count[] == 1
    @test v2.data.data.rc.count[] == 1
    @test isapprox(real(inner(v1, v1)), norm(v1)^2)
    @test isfinite(abs(inner(v1, v2)))
    @test isfinite(norm(v1, Inf))
    @test isfinite(norm(v1, 1))
    @test v1.data.data.rc.count[] == 1
    @test v2.data.data.rc.count[] == 1
    CUDA.unsafe_free!(v1.data)
    CUDA.unsafe_free!(v2.data)

    for Vd in (U1Space(0 => 2, 1 => 3, -1 => 2), Vsu)
        d = DiagonalTensorMap(CUDA.randn(ComplexF64, reduceddim(Vd)), Vd)
        @test d.data.data.rc.count[] == 1
        dp = permute(d, ((2,), (1,)))
        dt = transpose(d, ((2,), (1,)))
        @test d.data.data.rc.count[] == 1
        @test dp.data.data.rc.count[] == 1
        @test dt.data.data.rc.count[] == 1
        TO.tensorfree!(dp, cu_alloc)
        TO.tensorfree!(dt, cu_alloc)
        TO.tensorfree!(d, cu_alloc)
    end
end

@timedtestset "Local device temporaries are released without GC (rank/cond/svdvals/eigvals/isposdef/normalize)" begin
    # `used_memory` must stay flat across repeated calls with GC disabled: each call frees
    # its internal input copy / singular values / norm scratch eagerly.
    function _leaked_bytes(f, t; n = 4)
        GC.gc(true); CUDA.reclaim(); CUDA.synchronize() # settle pool, then re-warm so
        f(t); CUDA.synchronize()                        # lazily (re)allocated workspaces precede u0
        u0 = CUDA.used_memory()
        GC.enable(false)
        try
            for _ in 1:n
                f(t)
            end
            CUDA.synchronize()
        finally
            GC.enable(true)
        end
        return Int64(CUDA.used_memory()) - Int64(u0)
    end
    _free_vals(v) = (CUDA.unsafe_free!(parent(v)); nothing)
    _free_t(r) = (CUDA.unsafe_free!((r isa AdjointTensorMap ? parent(r) : r).data); nothing)
    cu_alloc_l = TO.CUDAAllocator{CUDA.DeviceMemory, CUDA.DeviceMemory, CUDA.DeviceMemory}()
    Vu = U1Space(0 => 24, 1 => 20, -1 => 20)
    Vs = Vect[SU2Irrep](0 => 6, 1 // 2 => 8, 1 => 4)
    for V in (Vu, Vs)
        t = TensorMap(CUDA.randn(ComplexF64, dim(V ← V)), V ← V)
        p = t * t' + one(t)
        d = DiagonalTensorMap(CUDA.rand(Float64, reduceddim(V)) .+ 1, V)
        sz = sizeof(t.data)
        for x in (t, t', d)
            @test _leaked_bytes(rank, x) < 1024 # neither the input copy nor `S` survive
            @test _leaked_bytes(cond, x) < 1024
            @test _leaked_bytes(normalize!, x) <= 0
            @test _leaked_bytes(_free_t ∘ normalize, x) <= 0
        end
        for x in (t, t')
            @test _leaked_bytes(_free_vals ∘ LinearAlgebra.svdvals, x) < 1024
            @test _leaked_bytes(_free_vals ∘ LinearAlgebra.eigvals, x) < 1024
        end
        @test _leaked_bytes(isposdef, p) < sz
        tcpu = TensorMap(Array(t.data), space(t))
        @test rank(t) == rank(tcpu) == rank(t')
        @test cond(t) ≈ cond(tcpu)
        @test parent(LinearAlgebra.svdvals(t)) ≈ CuArray(parent(LinearAlgebra.svdvals(tcpu)))
        TO.tensorfree!(t, cu_alloc_l)
        TO.tensorfree!(p, cu_alloc_l)
        TO.tensorfree!(d, cu_alloc_l)
    end
end

function _with_disallowscalar(f)
    gac = parentmodule(CUDA.allowscalar)
    return task_local_storage(f, :ScalarIndexing, gac.ScalarDisallowed)
end

@timedtestset "GPU one!/id/isometry, findtruncated/truncation_error!, and exp!/sqrt/log refcount hygiene" begin
    cu_alloc = TO.CUDAAllocator{CUDA.DeviceMemory, CUDA.DeviceMemory, CUDA.DeviceMemory}()

    # 1. `findtruncated` (TruncationByOrder / TruncationByError) & `truncation_error!`
    #    must release per-sector derived views so parent `DataRef.rc` stays 1.
    for V in (U1Space(0 => 16, 1 => 16, -1 => 16), Vect[SU2Irrep](0 => 16, 1 // 2 => 16, 1 => 16))
        sv = TensorKit.SectorVector(CUDA.rand(Float64, reduceddim(V)), TensorKit.diagonalblockstructure(V ← V))
        @test sv.data.data.rc.count[] == 1

        r_ord = MatrixAlgebraKit.findtruncated(sv, truncrank(10))
        @test sv.data.data.rc.count[] == 1
        @test r_ord.data.data.rc.count[] == 1

        r_err = MatrixAlgebraKit.findtruncated(sv, truncerror(; atol = 1e-2))
        @test sv.data.data.rc.count[] == 1
        @test r_err.data.data.rc.count[] == 1

        sv2 = copy(sv)
        err = MatrixAlgebraKit.truncation_error!(sv2, r_ord)
        @test isfinite(err)
        @test sv2.data.data.rc.count[] == 1
        @test r_ord.data.data.rc.count[] == 1

        # Verify numerical parity with CPU
        sv_cpu = TensorKit.SectorVector(Array(parent(sv)), sv.structure)
        r_ord_cpu = MatrixAlgebraKit.findtruncated(sv_cpu, truncrank(10))
        r_err_cpu = MatrixAlgebraKit.findtruncated(sv_cpu, truncerror(; atol = 1e-2))
        @test Array(parent(r_ord)) == parent(r_ord_cpu)
        @test Array(parent(r_err)) == parent(r_err_cpu)
        @test err ≈ MatrixAlgebraKit.truncation_error!(copy(sv_cpu), r_ord_cpu)

        CUDA.unsafe_free!(parent(r_ord))
        CUDA.unsafe_free!(parent(r_err))
        CUDA.unsafe_free!(parent(sv2))
        CUDA.unsafe_free!(parent(sv))
    end

    # 2. `TensorKit.one!(::AnyGPUMatrix)` / `id` / `id!` / `isomorphism!` / `unitary!` / `isometry!` / `inv`
    #    must keep `rc == 1`, work on wrapped/non-contiguous GPU matrices with scalar indexing off,
    #    and free eagerly without GC.
    _with_disallowscalar() do
        for T in (Float32, ComplexF32, Float64, ComplexF64)
        V = U1Space(0 => 8, 1 => 6, -1 => 4)
        t_id = TensorKit.id(CuVector{T, CUDA.DeviceMemory}, V)
        CUDA.synchronize()
        @test t_id.data.data.rc.count[] == 1
        @test Array(t_id.data) == TensorKit.id(T, V).data
        sz = sizeof(t_id.data)
        u0 = CUDA.used_memory()
        TO.tensorfree!(t_id, cu_alloc)
        CUDA.synchronize()
        u1 = CUDA.used_memory()
        @test t_id.data.data.freed
        @test t_id.data.data.rc.count[] == 0
        @test Int64(u0) - Int64(u1) >= sz

        # `id!` and `one!(t')` (`AdjointTensorMap`)
        t_mut = TensorMap(CUDA.randn(T, dim(V ← V)), V ← V)
        TensorKit.id!(t_mut)
        @test t_mut.data.data.rc.count[] == 1
        @test Array(t_mut.data) == TensorKit.id(T, V).data
        t_adj = TensorMap(CUDA.randn(T, dim(V ← V)), V ← V)
        TensorKit.one!(t_adj')
        @test t_adj.data.data.rc.count[] == 1
        @test Array(t_adj.data) == TensorKit.id(T, V).data
        TO.tensorfree!(t_mut, cu_alloc)
        TO.tensorfree!(t_adj, cu_alloc)

        # `inv` (calls `one!` on blocks)
        t_inv_in = TensorMap(CUDA.randn(T, dim(V ← V)), V ← V)
        t_inv_in_cpu = TensorMap(Array(t_inv_in.data), space(t_inv_in))
        t_inv = inv(t_inv_in)
        @test t_inv.data.data.rc.count[] == 1
        @test Array(t_inv.data) ≈ inv(t_inv_in_cpu).data
        TO.tensorfree!(t_inv, cu_alloc)
        TO.tensorfree!(t_inv_in, cu_alloc)

        # Non-square isometry
        W_iso = V ⊗ (oneunit(V) ⊕ oneunit(V)) ← V
        w = TensorKit.isometry(CuVector{T, CUDA.DeviceMemory}, W_iso)
        @test w.data.data.rc.count[] == 1
        @test Array(w.data) == TensorKit.isometry(T, W_iso).data
        idV = TensorKit.id(CuVector{T, CUDA.DeviceMemory}, V)
        @test w' * w ≈ idV
        TO.tensorfree!(w, cu_alloc)
        TO.tensorfree!(idV, cu_alloc)

        # Isomorphism & unitary (with CPU parity)
        iso = TensorKit.isomorphism(CuVector{T, CUDA.DeviceMemory}, V ⊗ V, V ⊗ V)
        @test iso.data.data.rc.count[] == 1
        @test Array(iso.data) == TensorKit.isomorphism(T, V ⊗ V, V ⊗ V).data
        TO.tensorfree!(iso, cu_alloc)
        uni = TensorKit.unitary(CuVector{T, CUDA.DeviceMemory}, V ⊗ V, V ⊗ V)
        @test uni.data.data.rc.count[] == 1
        @test Array(uni.data) == TensorKit.unitary(T, V ⊗ V, V ⊗ V).data
        TO.tensorfree!(uni, cu_alloc)

        # Empty-sector space & empty GPU matrices (`0×4` and `4×0`)
        Ve = U1Space(0 => 0, 1 => 4)
        te = TensorKit.id(CuVector{T, CUDA.DeviceMemory}, Ve)
        @test te.data.data.rc.count[] == 1
        @test Array(te.data) == TensorKit.id(T, Ve).data
        TO.tensorfree!(te, cu_alloc)
        for sz_e in ((0, 4), (4, 0))
            b_empty = CUDA.zeros(T, sz_e...)
            TensorKit.one!(b_empty)
            @test b_empty.data.rc.count[] == 1
            CUDA.unsafe_free!(b_empty)
        end

        # Wrapped & non-contiguous GPU matrices: Adjoint, Transpose, SubArray, wide (m < n)
        M_wide = fill!(CuMatrix{T}(undef, 3, 5), T(2))
        @test M_wide.data.rc.count[] == 1
        TensorKit.one!(M_wide)
        @test M_wide.data.rc.count[] == 1
        @test Array(M_wide) == Matrix{T}(LinearAlgebra.I, 3, 5)
        CUDA.unsafe_free!(M_wide)

        M_adj = fill!(CuMatrix{T}(undef, 4, 3), T(2))
        @test M_adj.data.rc.count[] == 1
        TensorKit.one!(adjoint(M_adj))
        @test M_adj.data.rc.count[] == 1
        @test Array(adjoint(M_adj)) == Matrix{T}(LinearAlgebra.I, 3, 4)
        CUDA.unsafe_free!(M_adj)

        M_tr = fill!(CuMatrix{T}(undef, 4, 3), T(2))
        @test M_tr.data.rc.count[] == 1
        TensorKit.one!(transpose(M_tr))
        @test M_tr.data.rc.count[] == 1
        @test Array(transpose(M_tr)) == Matrix{T}(LinearAlgebra.I, 3, 4)
        CUDA.unsafe_free!(M_tr)

        M_sub = fill!(CuMatrix{T}(undef, 5, 5), T(2))
        @test M_sub.data.rc.count[] == 1
        V_sub = view(M_sub, 1:2, 1:2)
        TensorKit.one!(V_sub)
        @test M_sub.data.rc.count[] == 1
        @test Array(V_sub) == Matrix{T}(LinearAlgebra.I, 2, 2)
        CUDA.unsafe_free!(M_sub)
    end
    end

    # 3. `exp!` / `sqrt` / `log` on Hermitian CuTensorMap: refcount hygiene + CPU parity
    Vh = U1Space(0 => 16, 1 => 12, -1 => 12)
    th = TensorMap(CUDA.randn(ComplexF64, dim(Vh ← Vh)), Vh ← Vh)
    th = (th + th') / 2
    th_cpu = TensorMap(Array(th.data), space(th))
    th_exp = copy(th)
    TensorKit.exp!(th_exp)
    @test th_exp.data.data.rc.count[] == 1
    @test Array(th_exp.data) ≈ TensorKit.exp!(copy(th_cpu)).data
    sz_e = sizeof(th_exp.data)
    CUDA.synchronize()
    u0 = CUDA.used_memory()
    TO.tensorfree!(th_exp, cu_alloc)
    CUDA.synchronize()
    u1 = CUDA.used_memory()
    @test th_exp.data.data.freed && th_exp.data.data.rc.count[] == 0
    @test Int64(u0) - Int64(u1) >= sz_e

    thp = th * th' + one(th)
    thp = (thp + thp') / 2
    thp_cpu = TensorMap(Array(thp.data), space(thp))
    for f in (sqrt, log)
        r = f(thp)
        @test r.data.data.rc.count[] == 1
        @test thp.data.data.rc.count[] == 1
        @test Array(r.data) ≈ f(thp_cpu).data
        TO.tensorfree!(r, cu_alloc)
    end
    TO.tensorfree!(thp, cu_alloc)
    TO.tensorfree!(th, cu_alloc)

    # 4. `findtruncated_svd` (all strategies incl. TruncationByValue), `scalar`, and
    #    `linalg` / `_reverse!` refcount hygiene with `allowscalar(false)`.
    _with_disallowscalar() do
        V = U1Space(0 => 12, 1 => 10, -1 => 8)
        sv = TensorKit.SectorVector(CUDA.rand(Float64, reduceddim(V)), TensorKit.diagonalblockstructure(V ← V))
        # Sort each sector descending to match `findtruncated_svd`'s sorted singular-value contract
        for c in keys(sv)
            b = TensorKit._blockview(sv, c)
            try
                sort!(b; rev = true)
            finally
                TensorKit._release_blockview!(b)
            end
        end
        sv_cpu = TensorKit.SectorVector(Array(parent(sv)), sv.structure)
        cutoff = 0.2
        for strat in (
                truncrank(8),
                truncerror(; atol = 1e-2),
                trunctol(; atol = cutoff),
                trunctol(; atol = cutoff, by = x -> x^2),
            )
            r_gpu = MatrixAlgebraKit.findtruncated_svd(sv, strat)
            r_cpu = MatrixAlgebraKit.findtruncated_svd(sv_cpu, strat)
            @test sv.data.data.rc.count[] == 1
            for c in keys(r_cpu)
                @test r_gpu[c] == r_cpu[c]
            end
            @test !(r_gpu isa TensorKit.SectorVector{<:Any, <:Any, <:CuArray})
            if r_gpu isa AbstractDict
                @test all(v -> !(v isa CuArray), values(r_gpu))
            end
        end
        CUDA.unsafe_free!(parent(sv))

        # `scalar` on zero-rank GPU TensorMap (nonzero and zero)
        s0 = TensorMap(CUDA.zeros(Float64, 1), one(V) ← one(V))
        @test scalar(s0) == 0.0
        @test s0.data.data.rc.count[] == 1
        s1 = TensorMap(CuArray([3.25]), one(V) ← one(V))
        @test scalar(s1) == 3.25
        @test s1.data.data.rc.count[] == 1
        TO.tensorfree!(s0, cu_alloc)
        TO.tensorfree!(s1, cu_alloc)

        # `pinv`, `\`, `/`, `catdomain`, `catcodomain`, `_reverse!`
        t1 = TensorMap(CUDA.randn(ComplexF64, dim(V ← V)), V ← V)
        t2 = TensorMap(CUDA.randn(ComplexF64, dim(V ← V)), V ← V)
        t1_cpu = TensorMap(Array(t1.data), space(t1))
        t2_cpu = TensorMap(Array(t2.data), space(t2))

        tp = LinearAlgebra.pinv(t1)
        @test t1.data.data.rc.count[] == 1 && tp.data.data.rc.count[] == 1
        @test Array(tp.data) ≈ LinearAlgebra.pinv(t1_cpu).data
        TO.tensorfree!(tp, cu_alloc)

        tl = t1 \ t2
        @test t1.data.data.rc.count[] == 1 && t2.data.data.rc.count[] == 1 && tl.data.data.rc.count[] == 1
        @test Array(tl.data) ≈ (t1_cpu \ t2_cpu).data
        TO.tensorfree!(tl, cu_alloc)

        # Mismatched-sector `\` and `/` on GPU ignore unused singular blocks
        let Vm1 = U1Space(0 => 2, 1 => 2), Vm2 = U1Space(0 => 2)
            tm1 = TensorMap(CUDA.zeros(Float64, dim(Vm1 ← Vm1)), Vm1 ← Vm1)
            bm0 = TensorKit._blockview(tm1, U1Irrep(0))
            try
                copy!(bm0, [2.0 1.0; 0.0 3.0]) # sector 1 stays all-zero (singular)
            finally
                TensorKit._release_blockview!(bm0)
            end
            tm2 = TensorMap(CUDA.randn(Float64, dim(Vm1 ← Vm2)), Vm1 ← Vm2)
            tml = tm1 \ tm2
            @test tm1.data.data.rc.count[] == 1 && tm2.data.data.rc.count[] == 1 && tml.data.data.rc.count[] == 1
            @test Array((tm1 * tml).data) ≈ Array(tm2.data)
            TO.tensorfree!(tml, cu_alloc); TO.tensorfree!(tm2, cu_alloc)

            tm3 = TensorMap(CUDA.randn(Float64, dim(Vm2 ← Vm1)), Vm2 ← Vm1)
            tmr = tm3 / tm1
            @test tm1.data.data.rc.count[] == 1 && tm3.data.data.rc.count[] == 1 && tmr.data.data.rc.count[] == 1
            @test Array((tmr * tm1).data) ≈ Array(tm3.data)
            TO.tensorfree!(tmr, cu_alloc); TO.tensorfree!(tm3, cu_alloc)
            TO.tensorfree!(tm1, cu_alloc)
        end

        tr = t1 / t2
        @test t1.data.data.rc.count[] == 1 && t2.data.data.rc.count[] == 1 && tr.data.data.rc.count[] == 1
        @test Array(tr.data) ≈ (t1_cpu / t2_cpu).data
        TO.tensorfree!(tr, cu_alloc)

        cd = TensorKit.catdomain(t1, t2)
        @test t1.data.data.rc.count[] == 1 && t2.data.data.rc.count[] == 1 && cd.data.data.rc.count[] == 1
        @test Array(cd.data) ≈ TensorKit.catdomain(t1_cpu, t2_cpu).data
        TO.tensorfree!(cd, cu_alloc)

        cc = TensorKit.catcodomain(t1, t2)
        @test t1.data.data.rc.count[] == 1 && t2.data.data.rc.count[] == 1 && cc.data.data.rc.count[] == 1
        @test Array(cc.data) ≈ TensorKit.catcodomain(t1_cpu, t2_cpu).data
        TO.tensorfree!(cc, cu_alloc)

        t_rev = copy(t1)
        TensorKit.Factorizations._reverse!(t_rev; dims = 1)
        @test t_rev.data.data.rc.count[] == 1
        @test Array(t_rev.data) == TensorKit.Factorizations._reverse!(copy(t1_cpu); dims = 1).data
        TO.tensorfree!(t_rev, cu_alloc)

        TO.tensorfree!(t1, cu_alloc)
        TO.tensorfree!(t2, cu_alloc)
    end
end

struct _SylvesterProbeMat{T, M <: CuMatrix{T}} <: AbstractMatrix{T}
    m::M
    outs::Vector{M}
end
Base.size(a::_SylvesterProbeMat) = size(a.m)
Base.getindex(a::_SylvesterProbeMat, i::Int, j::Int) = a.m[i, j]
function LinearAlgebra.sylvester(a::_SylvesterProbeMat, b::_SylvesterProbeMat, c::_SylvesterProbeMat)
    x_cpu = CUDA.@allowscalar LinearAlgebra.sylvester(Array(a.m), Array(b.m), Array(c.m))
    x = CuMatrix(x_cpu)
    push!(a.outs, x)
    return x
end

struct _SylvesterProbeTensor{T, S <: IndexSpace, I <: Sector, M <: _SylvesterProbeMat{T}} <: AbstractTensorMap{T, S, 1, 1}
    V::TensorMapSpace{S, 1, 1}
    blks::TensorKit.SectorDict{I, M}
end
TensorKit.space(t::_SylvesterProbeTensor) = t.V
TensorKit.block(t::_SylvesterProbeTensor, c::Sector) = t.blks[c]
TensorKit.blocksectors(t::_SylvesterProbeTensor) = keys(t.blks)
TensorKit.storagetype(::Type{<:_SylvesterProbeTensor{T, S, I, M}}) where {T, S, I, M} = CuVector{T, CUDA.DeviceMemory}

@timedtestset "G6 GPU blockview release for ==, real/imag, findtruncated_svd(TruncationByValue), and sylvester" begin
    cu_alloc = TO.CUDAAllocator{CUDA.DeviceMemory, CUDA.DeviceMemory, CUDA.DeviceMemory}()
    _with_disallowscalar() do
        V = U1Space(0 => 8, 1 => 6, -1 => 5)
        W = V ⊗ V ← V ⊗ V

        t1 = TensorMap(CUDA.randn(ComplexF64, dim(W)), W)
        t2 = copy(t1)
        t3 = TensorMap(CUDA.randn(ComplexF64, dim(W)), W)
        Vother = U1Space(0 => 8, 1 => 6)
        t_mismatch = TensorMap(CUDA.randn(ComplexF64, dim(Vother ⊗ Vother ← Vother ⊗ Vother)), Vother ⊗ Vother ← Vother ⊗ Vother)

        @test t1 == t2
        @test !(t1 == t3)
        @test !(t1 == t_mismatch)
        @test t1' == t2'
        @test !(t1' == t3')
        @test t1.data.data.rc.count[] == 1
        @test t2.data.data.rc.count[] == 1
        @test t3.data.data.rc.count[] == 1
        @test t_mismatch.data.data.rc.count[] == 1

        d1 = DiagonalTensorMap(CUDA.randn(ComplexF64, reduceddim(V)), V)
        d2 = copy(d1)
        @test d1 == d2
        @test d1.data.data.rc.count[] == 1
        @test d2.data.data.rc.count[] == 1

        t1_cpu = TensorMap(Array(t1.data), space(t1))
        for src in (t1, t1')
            src_cpu = src isa AdjointTensorMap ? t1_cpu' : t1_cpu
            tr = real(src)
            ti = imag(src)
            @test tr.data.data.rc.count[] == 1
            @test ti.data.data.rc.count[] == 1
            @test t1.data.data.rc.count[] == 1
            @test Array(tr.data) == real(src_cpu).data
            @test Array(ti.data) == imag(src_cpu).data
            TO.tensorfree!(tr, cu_alloc)
            TO.tensorfree!(ti, cu_alloc)
        end

        dr = real(d1)
        di = imag(d1)
        @test dr.data.data.rc.count[] == 1
        @test di.data.data.rc.count[] == 1
        @test d1.data.data.rc.count[] == 1
        TO.tensorfree!(dr, cu_alloc)
        TO.tensorfree!(di, cu_alloc)
        TO.tensorfree!(d1, cu_alloc)
        TO.tensorfree!(d2, cu_alloc)

        TO.tensorfree!(t1, cu_alloc)
        TO.tensorfree!(t2, cu_alloc)
        TO.tensorfree!(t3, cu_alloc)
        TO.tensorfree!(t_mismatch, cu_alloc)

        # `findtruncated_svd(::GPUSectorVector, ::TruncationByValue)` non-empty (sorted keys) & empty
        sv = TensorKit.SectorVector(CUDA.rand(Float64, reduceddim(V)) .* 0.02, TensorKit.diagonalblockstructure(V ← V))
        for c in keys(sv)
            b = TensorKit._blockview(sv, c)
            try
                sort!(b; rev = true)
            finally
                TensorKit._release_blockview!(b)
            end
        end
        sv_cpu = TensorKit.SectorVector(Array(parent(sv)), sv.structure)
        inds_gpu = MatrixAlgebraKit.findtruncated_svd(sv, trunctol(; atol = 1e-2))
        inds_cpu = MatrixAlgebraKit.findtruncated_svd(sv_cpu, trunctol(; atol = 1e-2))
        @test sv.data.data.rc.count[] == 1
        @test collect(keys(inds_gpu)) == collect(keys(inds_cpu))
        @test all(c -> inds_gpu[c] == inds_cpu[c], keys(inds_cpu))
        CUDA.unsafe_free!(parent(sv))

        Vempty = U1Space()
        sv_empty = TensorKit.SectorVector(CuVector{Float64, CUDA.DeviceMemory}(undef, 0), TensorKit.diagonalblockstructure(Vempty ← Vempty))
        inds_empty = MatrixAlgebraKit.findtruncated_svd(sv_empty, trunctol(; atol = 1e-2))
        @test isempty(inds_empty)
        CUDA.unsafe_free!(parent(sv_empty))

        # `sylvester` releases returned owned storage `x` eagerly
        Vs = U1Space(0 => 3, 1 => 2)
        cu_outs = CuMatrix{ComplexF64, CUDA.DeviceMemory}[]
        _mk_probe(tcpu) = _SylvesterProbeTensor(
            space(tcpu),
            TensorKit.SectorDict(
                c => _SylvesterProbeMat(CuMatrix(b), cu_outs) for (c, b) in blocks(tcpu)
            ),
        )
        A_cpu = randn(ComplexF64, Vs ← Vs) + 4 * id(ComplexF64, Vs)
        B_cpu = randn(ComplexF64, Vs ← Vs) + 4 * id(ComplexF64, Vs)
        C_cpu = randn(ComplexF64, Vs ← Vs)
        Ap, Bp, Cp = _mk_probe(A_cpu), _mk_probe(B_cpu), _mk_probe(C_cpu)
        tsyl = LinearAlgebra.sylvester(Ap, Bp, Cp)
        CUDA.synchronize()
        @test length(cu_outs) == length(blocksectors(Vs ← Vs))
        @test all(x -> x.data.freed && x.data.rc.count[] == 0, cu_outs)
        @test tsyl.data.data.rc.count[] == 1
        @test Array(tsyl.data) ≈ LinearAlgebra.sylvester(A_cpu, B_cpu, C_cpu).data
        TO.tensorfree!(tsyl, cu_alloc)
        for p in (Ap, Bp, Cp), (_, bm) in p.blks
            CUDA.unsafe_free!(bm.m)
        end
    end
end
