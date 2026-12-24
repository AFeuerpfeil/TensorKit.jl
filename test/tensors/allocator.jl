using Test, TestExtras
using TensorKit
using TensorKit: AdjointTensorMap, _transform_subblocks, treetracer, treepermuter,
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
                threw = any(ex -> ex isa TaskFailedException && ex.task.exception isa InjectedAllocError, e.exceptions)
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
        V1, V2, V3, V4 = V
        A = randn(Float64, V1 ⊗ V2 ⊗ V3)
        B = randn(Float64, V3' ⊗ V2' ⊗ V4)
        C = zeros(Float64, V4 ← V1)
        @tensor Cref[d; a] := A[a b c] * B[c b d]

        # `_blas_contract!` with copyA, copyB, copyC all true
        check_balanced_and_exception_safe(; min_allocs = 3) do alloc
            fill!(C, 0.0)
            TO.tensorcontract!(
                C, A, ((1,), (2, 3)), false, B, ((2, 1), (3,)), false, ((2,), (1,)),
                1.0, 0.0, TO.DefaultBackend(), alloc
            )
            @test C ≈ Cref
        end

        # `_blas_contract!` with operation-level exception (unknown backend after Anew alloc)
        buf = TO.BufferAllocator()
        alloc = TrackingAllocator(buf)
        @test_throws ArgumentError TensorKit.blas_contract!(
            C, A, ((1,), (2, 3)), B, ((2, 1), (3,)), ((2,), (1,)),
            1.0, 0.0, TO.NoBackend(), alloc
        )
        @test alloc.allocs >= 1
        @test is_balanced(alloc)
        @test isempty(buf)
    end

    # `_generic_blas_contract!` path (non-`TensorMap` operand `BraidingTensor`)
    V1, V2 = VRepU₁[1], VRepU₁[2]
    τ = BraidingTensor(V1, V2) # V2 ⊗ V1 ← V1 ⊗ V2
    B = randn(Float64, V1 ⊗ V2 ← V1)
    @tensor Cref[e; a b] := τ[a b; c d] * B[c d; e]
    C = similar(Cref)
    check_balanced_and_exception_safe(; min_allocs = 1) do alloc
        fill!(C, 0.0)
        TO.tensorcontract!(
            C, τ, ((1, 2), (3, 4)), false, B, ((1, 2), (3,)), false, ((3,), (1, 2)),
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
    C = zeros(ComplexF64, V4 ← V1)
    @planar Cref[d; a] := A[a b c] * B[c b d]
    check_balanced_and_exception_safe(; min_allocs = 3) do alloc
        fill!(C, 0.0)
        planarcontract!(
            C, A, ((1,), (2, 3)), B, ((2, 1), (3,)), ((2,), (1,)),
            1.0, 0.0, TO.DefaultBackend(), alloc
        )
        @test C ≈ Cref
    end

    # `planarcontract!` with `BraidingTensor` on the left (B out of layout)
    τ = BraidingTensor(V1, V2) # V2 ⊗ V1 ← V1 ⊗ V2
    Bl = randn(ComplexF64, V2 ← V2' ⊗ V1')
    @planar Clref[a b; e] := τ[a b; c d] * Bl[e; d c]
    Cl = similar(Clref)
    check_balanced_and_exception_safe(; min_allocs = 1) do alloc
        fill!(Cl, 0.0)
        planarcontract!(
            Cl, τ, ((1, 2), (3, 4)), Bl, ((3, 2), (1,)), ((1, 2), (3,)),
            1.0, 0.0, TO.DefaultBackend(), alloc
        )
        @test Cl ≈ Clref
    end

    # `planarcontract!` with `BraidingTensor` on the right (A out of layout)
    Ar = randn(ComplexF64, V2' ⊗ V1' ← V2)
    @planar Crref[e; c d] := Ar[a b; e] * τ[a b; c d]
    Cr = similar(Crref)
    check_balanced_and_exception_safe(; min_allocs = 1) do alloc
        fill!(Cr, 0.0)
        planarcontract!(
            Cr, Ar, ((3,), (1, 2)), τ, ((1, 2), (3, 4)), ((1,), (2, 3)),
            1.0, 0.0, TO.DefaultBackend(), alloc
        )
        @test Cr ≈ Crref
    end

    # `add_transform_kernel!` with partial buffer allocation failure (ntasks = 2)
    tsrc = randn(ComplexF64, V1 ⊗ V2 ⊗ V3 ← V4 ⊗ V5)
    p = ((1, 3), (5, 2, 4))
    tdst = zeros(ComplexF64, permute(space(tsrc), p))
    xf_add = treepermuter(storagetype(tdst), space(tdst), space(tsrc), p)
    @assert TensorKit.buffersize(xf_add) > 0 && length(xf_add.data) >= 2
    dst_s, src_s = _transform_subblocks(tdst, tsrc, xf_add)
    check_balanced_and_exception_safe(; min_allocs = 2) do alloc
        add_transform_kernel!(
            dst_s, src_s, p, false, xf_add, 1.0, 0.0, TO.DefaultBackend(), alloc, 2
        )
    end

    # `trace_transform_kernel!` with partial buffer allocation failure (ntasks = 2)
    ttr = randn(ComplexF64, V1 ⊗ V2 ⊗ V3 ← V1 ⊗ V2 ⊗ V3)
    ptr, qtr = ((2,), (5,)), ((1, 3), (4, 6))
    tdst_tr = zeros(ComplexF64, V2 ← V2)
    xf_tr = treetracer(storagetype(tdst_tr), space(tdst_tr), space(ttr), ptr, qtr)
    @assert TensorKit.buffersize(xf_tr) > 0 && length(xf_tr.data) >= 2
    dst_tr, src_tr = _transform_subblocks(tdst_tr, ttr, xf_tr)
    check_balanced_and_exception_safe(; min_allocs = 2) do alloc
        trace_transform_kernel!(
            dst_tr, src_tr, ptr, qtr, xf_tr, 1.0, 0.0, TO.DefaultBackend(), alloc, 2
        )
    end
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
