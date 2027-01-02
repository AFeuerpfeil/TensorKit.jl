using Test, TestExtras
using TensorKit
using TensorKit: AdjointTensorMap, _transform_subblocks, treetracer, treetransposer,
    add_transform_kernel!, trace_transform_kernel!, planarcontract!, planartrace!
using TensorOperations: TensorOperations as TO, @tensor

struct InjectedAllocError <: Exception
    n::Int
end

mutable struct TrackingAllocator{Inner}
    inner::Inner
    allocs::Int
    frees::Int
    live::IdSet{Any}
    double_frees::Int
    checkpoints::Int
    resets::Int
    fail_on::Int
    lock::ReentrantLock
end
function TrackingAllocator(inner = TO.DefaultAllocator(); fail_on::Int = 0)
    return TrackingAllocator{typeof(inner)}(
        inner, 0, 0, IdSet{Any}(), 0, 0, 0, fail_on, ReentrantLock()
    )
end
function reset_counts!(a::TrackingAllocator; fail_on::Int = 0)
    lock(a.lock) do
        a.allocs = 0
        a.frees = 0
        empty!(a.live)
        a.double_frees = 0
        a.checkpoints = 0
        a.resets = 0
        a.fail_on = fail_on
    end
    return a
end
function is_balanced(a::TrackingAllocator)
    return a.allocs == a.frees && isempty(a.live) && a.double_frees == 0 &&
        a.checkpoints == a.resets
end

function TO.tensoralloc(
        ::Type{A}, structure, istemp::Val{true}, alloc::TrackingAllocator
    ) where {A <: AbstractArray}
    n = lock(alloc.lock) do
        alloc.fail_on > 0 && alloc.allocs + 1 == alloc.fail_on && return -(alloc.allocs + 1)
        alloc.allocs += 1
    end
    n < 0 && throw(InjectedAllocError(-n))
    buf = TO.tensoralloc(A, structure, istemp, alloc.inner)
    lock(alloc.lock) do
        push!(alloc.live, buf)
    end
    return buf
end
function TO.tensoralloc(
        ::Type{A}, structure, istemp::Val{false}, alloc::TrackingAllocator
    ) where {A <: AbstractArray}
    return TO.tensoralloc(A, structure, istemp, alloc.inner)
end
function TO.tensorfree!(buf::AbstractArray, alloc::TrackingAllocator)
    lock(alloc.lock) do
        alloc.frees += 1
        if buf in alloc.live
            delete!(alloc.live, buf)
        else
            alloc.double_frees += 1
        end
    end
    return TO.tensorfree!(buf, alloc.inner)
end
function TO.allocator_checkpoint!(alloc::TrackingAllocator)
    lock(alloc.lock) do
        alloc.checkpoints += 1
    end
    return TO.allocator_checkpoint!(alloc.inner)
end
function TO.allocator_reset!(alloc::TrackingAllocator, cp)
    lock(alloc.lock) do
        alloc.resets += 1
    end
    return TO.allocator_reset!(alloc.inner, cp)
end

function check_balanced_and_exception_safe(f; min_allocs::Int = 1)
    buf = TO.BufferAllocator()
    alloc = TrackingAllocator(buf)
    f(alloc)
    total = alloc.allocs
    @test total >= min_allocs
    @test is_balanced(alloc)
    @test isempty(buf)

    for k in 1:total
        reset_counts!(alloc; fail_on = k)
        threw = false
        try
            f(alloc)
        catch e
            # `taskforeach` wraps worker exceptions in a `CompositeException`
            if e isa InjectedAllocError
                threw = e.n == k
            elseif e isa CompositeException
                threw = any(
                    ex -> ex isa TaskFailedException &&
                        ex.task.exception isa InjectedAllocError &&
                        ex.task.exception.n == k,
                    e.exceptions
                )
            else
                rethrow()
            end
        end
        @test threw
        @test alloc.allocs == k - 1
        @test is_balanced(alloc)
        @test isempty(buf)
    end
    return total
end

@timedtestset "TrackingAllocator: contraction alloc/free balance & exception safety" begin
    using .TestSetup: VRepU₁, VRepSU₂, VfRepSU₂
    for V in (VRepU₁, VRepSU₂, VfRepSU₂)
        V1, V2, V3, V4, V5 = V
        # Contraction forcing copyA, copyB, and copyC all true in `_blas_contract!`
        A = randn(Float64, V1 ⊗ V3 ⊗ V2)
        B = randn(Float64, V4 ⊗ V3' ⊗ V5)
        @tensor Cref[a e; b d] := A[a c b] * B[d c e]
        C = similar(Cref)
        pA, pB, pAB = ((1, 3), (2,)), ((2,), (1, 3)), ((1, 4), (2, 3))

        check_balanced_and_exception_safe(; min_allocs = 3) do alloc
            fill!(C, 0.0)
            TO.tensorcontract!(
                C, A, pA, false, B, pB, false, pAB,
                1.0, 0.0, TO.DefaultBackend(), alloc
            )
            @test C ≈ Cref
        end

        # `_blas_contract!` with operation-level exception (unknown backend after Anew alloc)
        buf = TO.BufferAllocator()
        alloc = TrackingAllocator(buf)
        @test_throws ArgumentError TensorKit.blas_contract!(
            C, A, pA, B, pB, pAB,
            1.0, 0.0, TO.NoBackend(), alloc
        )
        @test alloc.allocs >= 1
        @test is_balanced(alloc)
        @test isempty(buf)

        # Mixed `copyA = false, copyB = true` (both `copyC = false` and `copyC = true`)
        Am = randn(Float64, V1 ⊗ V2 ← V3)
        Bm = randn(Float64, V4 ⊗ V3 ⊗ V5)
        @tensor Cm0ref[a b; d e] := Am[a b; c] * Bm[d c e]
        Cm0 = similar(Cm0ref)
        check_balanced_and_exception_safe(; min_allocs = 1) do alloc
            fill!(Cm0, 0.0)
            TO.tensorcontract!(
                Cm0, Am, ((1, 2), (3,)), false, Bm, ((2,), (1, 3)), false, ((1, 2), (3, 4)),
                1.0, 0.0, TO.DefaultBackend(), alloc
            )
            @test Cm0 ≈ Cm0ref
        end
        @tensor Cm1ref[a e; b d] := Am[a b; c] * Bm[d c e]
        Cm1 = similar(Cm1ref)
        check_balanced_and_exception_safe(; min_allocs = 2) do alloc
            fill!(Cm1, 0.0)
            TO.tensorcontract!(
                Cm1, Am, ((1, 2), (3,)), false, Bm, ((2,), (1, 3)), false, ((1, 4), (2, 3)),
                1.0, 0.0, TO.DefaultBackend(), alloc
            )
            @test Cm1 ≈ Cm1ref
        end
    end

    # `_generic_blas_contract!` path (non-`TensorMap` operand `BraidingTensor`)
    V1, V2 = VRepU₁[1], VRepU₁[2]
    bt = BraidingTensor(V1, V2) # V2 ⊗ V1 ← V1 ⊗ V2
    B = randn(Float64, V1 ⊗ V2 ← V1)
    @tensor Cref[e; a b] := bt[a b; c d] * B[c d; e]
    C = similar(Cref)
    check_balanced_and_exception_safe(; min_allocs = 1) do alloc
        fill!(C, 0.0)
        TO.tensorcontract!(
            C, bt, ((1, 2), (3, 4)), false, B, ((1, 2), (3,)), false, ((3,), (1, 2)),
            1.0, 0.0, TO.DefaultBackend(), alloc
        )
        @test C ≈ Cref
    end
end

@timedtestset "TrackingAllocator: planar, braiding, and transform kernels" begin
    using .TestSetup: Vfib
    V1, V2, V3, V4, V5 = Vfib

    # `_planarcontract_nonbosonic!` with A′ and B′ copies and non-direct output AB
    A = randn(ComplexF64, V1 ⊗ V2 ⊗ V3)
    B = randn(ComplexF64, V3' ⊗ V2' ⊗ V4)
    @planar Cref[d; a] := A[a b c] * B[c b d]
    C = similar(Cref)
    check_balanced_and_exception_safe(; min_allocs = 3) do alloc
        fill!(C, 0.0)
        planarcontract!(
            C, A, ((1,), (2, 3)), B, ((2, 1), (3,)), ((2,), (1,)),
            1.0, 0.0, TO.DefaultBackend(), alloc
        )
        @test C ≈ Cref
    end

    # `planarcontract!` with `BraidingTensor` on the left (B out of layout)
    bt = BraidingTensor(V1, V2) # V2 ⊗ V1 ← V1 ⊗ V2
    Bl = randn(ComplexF64, V2 ⊗ V1 ⊗ V2)
    @planar Clref[a b; e] := bt[a b; c d] * Bl[e c d]
    Cl = similar(Clref)
    check_balanced_and_exception_safe(; min_allocs = 1) do alloc
        fill!(Cl, 0.0)
        planarcontract!(
            Cl, bt, ((1, 2), (3, 4)), Bl, ((2, 3), (1,)), ((1, 2), (3,)),
            1.0, 0.0, TO.DefaultBackend(), alloc
        )
        @test Cl ≈ Clref
    end

    # `planarcontract!` with `BraidingTensor` on the right (A out of layout)
    Ar = randn(ComplexF64, V1 ⊗ V1 ⊗ V1' ← V2)
    @planar Crref[e f; c d] := Ar[e f b; a] * bt[a b; c d]
    Cr = similar(Crref)
    check_balanced_and_exception_safe(; min_allocs = 1) do alloc
        fill!(Cr, 0.0)
        planarcontract!(
            Cr, Ar, ((1, 2), (4, 3)), bt, ((1, 2), (3, 4)), ((1, 2), (3, 4)),
            1.0, 0.0, TO.DefaultBackend(), alloc
        )
        @test Cr ≈ Crref
    end

    # `add_transform_kernel!` with partial buffer allocation failure (ntasks = 2)
    tsrc = randn(ComplexF64, V1 ⊗ V2 ⊗ V3 ← V4 ⊗ V5)
    p = ((1,), (4, 5, 3, 2))
    tdst = zeros(ComplexF64, transpose(space(tsrc), p))
    xf_add = treetransposer(storagetype(tdst), space(tdst), space(tsrc), p, false)
    @test TensorKit.buffersize(xf_add) > 0 && length(xf_add.data) >= 2
    dst_s, src_s = _transform_subblocks(tdst, tsrc, xf_add)
    p2 = (TO.linearize(p), ())
    check_balanced_and_exception_safe(; min_allocs = 2) do alloc
        add_transform_kernel!(
            dst_s, src_s, p2, false, xf_add, 1.0, 0.0, TO.DefaultBackend(), alloc, 2
        )
    end
    for nbad in (0, -1)
        alloc = TrackingAllocator()
        add_transform_kernel!(
            dst_s, src_s, p2, false, xf_add, 1.0, 0.0, TO.DefaultBackend(), alloc, nbad
        )
        @test alloc.allocs == 0 && is_balanced(alloc)
    end

    # `trace_transform_kernel!` with partial buffer allocation failure (ntasks = 2);
    # use a (2, 2) destination so Fibonacci recoupling has `size(U, 1) > 1` (`buffersize > 0`).
    ttr = randn(ComplexF64, V1 ⊗ V2 ⊗ V3 ← V1 ⊗ V2 ⊗ V3)
    ptr, qtr = ((2, 3), (5, 6)), ((1,), (4,))
    tdst_tr = zeros(ComplexF64, V2 ⊗ V3 ← V2 ⊗ V3)
    xf_tr = treetracer(storagetype(tdst_tr), space(tdst_tr), space(ttr), ptr, qtr)
    @test TensorKit.buffersize(xf_tr) > 0 && length(xf_tr.data) >= 2
    dst_tr, src_tr = _transform_subblocks(tdst_tr, ttr, xf_tr)
    check_balanced_and_exception_safe(; min_allocs = 2) do alloc
        trace_transform_kernel!(
            dst_tr, src_tr, ptr, qtr, xf_tr, 1.0, 0.0, TO.DefaultBackend(), alloc, 2
        )
    end
    for nbad in (0, -1)
        alloc = TrackingAllocator()
        trace_transform_kernel!(
            dst_tr, src_tr, ptr, qtr, xf_tr, 1.0, 0.0, TO.DefaultBackend(), alloc, nbad
        )
        @test alloc.allocs == 0 && is_balanced(alloc)
    end

    @test_throws ArgumentError TensorKit.set_num_transformer_threads(0)
    @test_throws ArgumentError TensorKit.set_num_transformer_threads(-1)
end

@timedtestset "tensorfree! forwarding on AdjointTensorMap" begin
    using .TestSetup: VRepU₁
    V1, V2, V3 = VRepU₁[1], VRepU₁[2], VRepU₁[3]
    alloc = TrackingAllocator()

    # TensorMap temporary wrapped in AdjointTensorMap
    TT = TensorMap{Float64, spacetype(V1), 2, 1, Vector{Float64}}
    t = TO.tensoralloc(TT, V1 ⊗ V2 ← V3, Val(true), alloc)
    tadj = adjoint(t)
    @test tadj isa AdjointTensorMap
    @test alloc.allocs == 1 && alloc.frees == 0
    @test TO.tensorfree!(tadj, alloc) === nothing
    @test is_balanced(alloc)

    # 1-argument default allocator fallback
    tdef = TO.tensoralloc(TT, V1 ⊗ V2 ← V3, Val(true))
    @test TO.tensorfree!(adjoint(tdef)) === nothing

    # DiagonalTensorMap: real adjoint returns self; explicit AdjointTensorMap forwards
    reset_counts!(alloc)
    DT = DiagonalTensorMap{ComplexF64, spacetype(V1), Vector{ComplexF64}}
    d = TO.tensoralloc(DT, V1 ← V1, Val(true), alloc)
    dadj = AdjointTensorMap(d)
    @test dadj isa AdjointTensorMap
    @test TO.tensorfree!(dadj, alloc) === nothing
    @test is_balanced(alloc)

    reset_counts!(alloc)
    DTr = DiagonalTensorMap{Float64, spacetype(V1), Vector{Float64}}
    dr = TO.tensoralloc(DTr, V1 ← V1, Val(true), alloc)
    @test adjoint(dr) === dr
    @test TO.tensorfree!(adjoint(dr), alloc) === nothing
    @test is_balanced(alloc)
end

struct InjectedFreeError <: Exception end
struct ThrowOnFirstFreeAllocator{T}
    inner::T
    armed::Base.RefValue{Bool}
end
TO.tensoralloc(::Type{A}, s, t::Val{true}, a::ThrowOnFirstFreeAllocator) where {A <: AbstractArray} =
    TO.tensoralloc(A, s, t, a.inner)
TO.tensoralloc(::Type{A}, s, t::Val{false}, a::ThrowOnFirstFreeAllocator) where {A <: AbstractArray} =
    TO.tensoralloc(A, s, t, a.inner)
TO.allocator_checkpoint!(a::ThrowOnFirstFreeAllocator) = TO.allocator_checkpoint!(a.inner)
TO.allocator_reset!(a::ThrowOnFirstFreeAllocator, cp) = TO.allocator_reset!(a.inner, cp)
function TO.tensorfree!(buf::AbstractArray, a::ThrowOnFirstFreeAllocator)
    TO.tensorfree!(buf, a.inner)
    if a.armed[]
        a.armed[] = false
        throw(InjectedFreeError())
    end
    return nothing
end

@timedtestset "Nested finally: throwing tensorfree! does not skip later frees or reset" begin
    using .TestSetup: VRepU₁
    V1, V2, V3, V4, V5 = VRepU₁
    A = randn(Float64, V1 ⊗ V3 ⊗ V2)
    B = randn(Float64, V4 ⊗ V3' ⊗ V5)
    @tensor Cref[a e; b d] := A[a c b] * B[d c e]
    C = similar(Cref)
    buf = TO.BufferAllocator()
    ta = ThrowOnFirstFreeAllocator(TrackingAllocator(buf), Ref(true))
    @test_throws InjectedFreeError TO.tensorcontract!(
        C, A, ((1, 3), (2,)), false, B, ((2,), (1, 3)), false, ((1, 4), (2, 3)),
        1.0, 0.0, TO.DefaultBackend(), ta
    )
    @test ta.inner.allocs >= 3
    @test is_balanced(ta.inner)
    @test isempty(buf)
end

mutable struct TraceForwardAllocator
    seen::Int
end
function TO.tensortrace!(
        C::AbstractArray, A::AbstractArray, p::TO.Index2Tuple, q::TO.Index2Tuple,
        conjA::Bool, α::Number, β::Number, backend, alloc::TraceForwardAllocator
    )
    alloc.seen += 1
    return TO.tensortrace!(C, A, p, q, conjA, α, β, backend, TO.DefaultAllocator())
end

@timedtestset "Allocator forwarding in tensortrace!, Bosonic planartrace!, trace_permute!" begin
    using .TestSetup: VRepU₁, VRepSU₂
    for V in (ℂ^3, VRepU₁[1], VRepSU₂[1])
        A = randn(ComplexF64, V ⊗ V ← V ⊗ V)
        Cref = similar(A, V ← V)
        C = similar(Cref)
        p, q = ((1,), (3,)), ((2,), (4,))
        TO.tensortrace!(Cref, A, p, q, false, 1.0, 0.0, TO.DefaultBackend(), TO.DefaultAllocator())

        # TO.tensortrace! (conjA = false and true)
        fill!(C, NaN)
        fa = TraceForwardAllocator(0)
        TO.tensortrace!(C, A, p, q, false, 1.0, 0.0, TO.DefaultBackend(), fa)
        @test fa.seen > 0
        @test C ≈ Cref

        Cconj_ref = similar(A, V' ← V')
        TO.tensortrace!(Cconj_ref, A, p, q, true, 1.0, 0.0, TO.DefaultBackend(), TO.DefaultAllocator())
        Cconj = similar(Cconj_ref)
        fill!(Cconj, NaN)
        fa.seen = 0
        TO.tensortrace!(Cconj, A, p, q, true, 1.0, 0.0, TO.DefaultBackend(), fa)
        @test fa.seen > 0
        @test Cconj ≈ Cconj_ref

        # Bosonic planartrace!
        fill!(C, NaN)
        fa.seen = 0
        planartrace!(C, A, p, q, 1.0, 0.0, TO.DefaultBackend(), fa)
        @test fa.seen > 0
        @test C ≈ Cref

        # Direct trace_permute!
        fill!(C, NaN)
        fa.seen = 0
        TensorKit.trace_permute!(C, A, p, q, 1.0, 0.0, TO.DefaultBackend(), fa)
        @test fa.seen > 0
        @test C ≈ Cref
    end

    # _with_pullback_temp checkpoint/free balance on allocation failure
    let A = randn(ComplexF64, ℂ^2 ← ℂ^2)
        check_balanced_and_exception_safe(; min_allocs = 1) do alloc
            TensorKit._with_pullback_temp(Float64, A, ((1,), (2,)), false, alloc) do tmp
                @test space(tmp) == space(A)
            end
        end
    end

    # trace_permute_pullback_ΔA! routes workspace E through _with_pullback_temp / allocator
    let V = U1Space(0 => 2, 1 => 2)
        A = randn(ComplexF64, V ⊗ V ← V ⊗ V)
        p, q = ((1,), (3,)), ((2,), (4,))
        ΔC = randn(ComplexF64, V ← V)
        ΔA_ref = zerovector(A)
        TensorKit.trace_permute_pullback_ΔA!(ΔA_ref, ΔC, A, p, q, 1.5 - 0.5im, TO.DefaultBackend())
        check_balanced_and_exception_safe(; min_allocs = 1) do alloc
            ΔA = zerovector(A)
            TensorKit.trace_permute_pullback_ΔA!(ΔA, ΔC, A, p, q, 1.5 - 0.5im, TO.DefaultBackend(), alloc)
            @test ΔA ≈ ΔA_ref
        end
    end

    # planartrace_pullback_ΔA! routes complex temp ΔAc through _with_pullback_temp / allocator
    let V = FibonacciAnyon
        V1 = Vect[V](:I => 2, :τ => 1)
        A = randn(Float64, V1 ⊗ V1 ← V1 ⊗ V1)
        p, q = ((1,), (3,)), ((2,), (4,))
        ΔC = randn(ComplexF64, V1 ← V1)
        ΔA_ref = zerovector(A)
        TensorKit.planartrace_pullback_ΔA!(ΔA_ref, ΔC, A, p, q, 1.0 + 0.5im, TO.DefaultBackend(), TO.DefaultAllocator())
        check_balanced_and_exception_safe(; min_allocs = 1) do alloc
            ΔA = zerovector(A)
            TensorKit.planartrace_pullback_ΔA!(ΔA, ΔC, A, p, q, 1.0 + 0.5im, TO.DefaultBackend(), alloc)
            @test ΔA ≈ ΔA_ref
        end
    end

    # twist_pb routes complex temp ΔAc through _with_pullback_temp / allocator
    let V = U1Space(0 => 2, 1 => 2)
        A = randn(Float64, V ⊗ V ← V ⊗ V)
        ΔC = randn(ComplexF64, space(A))
        ΔA_ref = zerovector(A)
        TensorKit.twist_pb(ΔA_ref, A, ΔC, A, (1, 3), 1.0 + 0.5im, TO.DefaultBackend(), TO.DefaultAllocator())
        check_balanced_and_exception_safe(; min_allocs = 1) do alloc
            ΔA = zerovector(A)
            TensorKit.twist_pb(ΔA, A, ΔC, A, (1, 3), 1.0 + 0.5im, TO.DefaultBackend(), alloc)
            @test ΔA ≈ ΔA_ref
        end
    end
end

@timedtestset "TrackingAllocator: BraidingTensor fallback materialization" begin
    using .TestSetup: Vfib
    V1, V2, V3 = Vfib[1], Vfib[2], Vfib[3]
    bt = BraidingTensor(V1, V2) # V2 ⊗ V1 ← V1 ⊗ V2
    bt_tm = TensorMap(bt)

    function check_braiding_fallback(A, A_tm, pA, B, B_tm, pB, pAB)
        VC = TO.tensorcontract_structure(A, pA, false, B, pB, false, pAB)
        Cref = zeros(ComplexF64, VC)
        planarcontract!(Cref, A_tm, pA, B_tm, pB, pAB, 1.0, 0.0, TO.DefaultBackend(), TO.DefaultAllocator())
        C = similar(Cref)
        check_balanced_and_exception_safe(; min_allocs = 1) do alloc
            fill!(C, 0.0)
            planarcontract!(C, A, pA, B, pB, pAB, 1.0, 0.0, TO.DefaultBackend(), alloc)
            @test C ≈ Cref
        end
    end

    # 1. Left BraidingTensor with length.(pA) != (2, 2)
    B1 = randn(ComplexF64, V1 ← V3)
    check_braiding_fallback(bt, bt_tm, ((1, 2, 4), (3,)), B1, B1, ((1,), (2,)), ((1, 2, 3), (4,)))

    # 2. Left BraidingTensor with non-direct output pAB (cyclic rotation: cod=(3,), dom=(2, 1))
    B2 = randn(ComplexF64, V1 ⊗ V2 ← V3)
    check_braiding_fallback(bt, bt_tm, ((1, 2), (3, 4)), B2, B2, ((1, 2), (3,)), ((3,), (2, 1)))

    # 3. Right BraidingTensor with length.(pB) != (2, 2)
    A3 = randn(ComplexF64, V3 ← V2)
    check_braiding_fallback(A3, A3, ((1,), (2,)), bt, bt_tm, ((1,), (3, 4, 2)), ((1,), (2, 3, 4)))

    # 4. Right BraidingTensor with non-direct output pAB (cyclic rotation: cod=(3, 2), dom=(1,))
    A4 = randn(ComplexF64, V3 ← V2 ⊗ V1)
    check_braiding_fallback(A4, A4, ((1,), (2, 3)), bt, bt_tm, ((1, 2), (3, 4)), ((3, 2), (1,)))

    # 5. BraidingTensor × BraidingTensor
    bt2 = BraidingTensor(V2, V1)
    bt2_tm = TensorMap(bt2)
    check_braiding_fallback(bt, bt_tm, ((1, 2), (3, 4)), bt2, bt2_tm, ((1, 2), (3, 4)), ((1, 2), (3, 4)))

    # ManualAllocator smoke check on materialized BraidingTensor fallback
    C5m = zeros(ComplexF64, TO.tensorcontract_structure(bt, ((1, 2), (3, 4)), false, bt2, ((1, 2), (3, 4)), false, ((1, 2), (3, 4))))
    C5ref = zeros(ComplexF64, space(C5m))
    planarcontract!(C5ref, bt_tm, ((1, 2), (3, 4)), bt2_tm, ((1, 2), (3, 4)), ((1, 2), (3, 4)), 1.0, 0.0, TO.DefaultBackend(), TO.DefaultAllocator())
    planarcontract!(C5m, bt, ((1, 2), (3, 4)), bt2, ((1, 2), (3, 4)), ((1, 2), (3, 4)), 1.0, 0.0, TO.DefaultBackend(), TO.ManualAllocator())
    @test C5m ≈ C5ref
end

@timedtestset "Mismatched-sector \\ and / ignore unused singular blocks" begin
    V1 = U1Space(0 => 2, 1 => 2)
    V2 = U1Space(0 => 2)
    t1 = zeros(Float64, V1 ← V1)
    copy!(block(t1, U1Irrep(0)), [2.0 1.0; 0.0 3.0]) # sector 1 remains all-zero (singular)

    t2 = randn(Float64, V1 ← V2)
    tl = t1 \ t2
    @test t1 * tl ≈ t2

    t3 = randn(Float64, V2 ← V1)
    tr = t3 / t1
    @test tr * t1 ≈ t3
end
