using Test
using Random
using LinearAlgebra
using TensorKit
using KrylovKit

const KrylovKitExt = Base.get_extension(TensorKit, :TensorKitKrylovKitExt)

@testset "TensorKitKrylovKitExt (CPU)" begin
    @test KrylovKitExt !== nothing

    rng = MersenneTwister(20260417)

    # Spaces covering Trivial, U1Irrep, Z2Irrep, FermionParity, SU2Irrep, and mixed products
    V_triv = ComplexSpace(3)
    V_cart = CartesianSpace(3)
    V_u1 = U1Space(-1 => 2, 0 => 3, 1 => 2)
    V_z2 = Z2Space(0 => 2, 1 => 3)
    V_fparity = Vect[FermionParity](0 => 2, 1 => 2)
    V_su2 = SU2Space(0 => 2, 1 // 2 => 2, 1 => 1)
    V_u1_su2 = Vect[Irrep[U₁] ⊠ Irrep[SU₂]](
        (0, 0) => 2, (0, 1 // 2) => 2, (1, 1 // 2) => 1, (-1, 1 // 2) => 1
    )
    V_fp_su2 = Vect[FermionParity ⊠ Irrep[SU₂]](
        (0, 0) => 2, (1, 1 // 2) => 2, (0, 1) => 1
    )
    V_u1_z2 = Vect[Irrep[U₁] ⊠ Irrep[ℤ₂]](
        (0, 0) => 2, (0, 1) => 2, (1, 0) => 1, (-1, 1) => 1
    )
    V_fib = Vect[FibonacciAnyon](:I => 2, :τ => 2)

    test_cases = [
        ("Trivial ComplexSpace", V_triv ⊗ V_triv ← V_triv ⊗ V_triv, true, (Float64, ComplexF64)),
        ("Trivial CartesianSpace", V_cart ⊗ V_cart ← V_cart ⊗ V_cart, true, (Float64,)),
        ("U1Irrep", V_u1 ⊗ V_u1 ← V_u1 ⊗ V_u1, true, (Float64, ComplexF64)),
        ("Z2Irrep", V_z2 ⊗ V_z2 ← V_z2 ⊗ V_z2, true, (Float64, ComplexF64)),
        ("FermionParity", V_fparity ⊗ V_fparity ← V_fparity ⊗ V_fparity, true, (Float64, ComplexF64)),
        ("SU2Irrep", V_su2 ⊗ V_su2 ← V_su2 ⊗ V_su2, false, (Float64, ComplexF64, Float32, ComplexF32)),
        ("FibonacciAnyon", V_fib ⊗ V_fib ← V_fib ⊗ V_fib, false, (Float64, ComplexF64)),
        ("U1 ⊠ SU2", V_u1_su2 ⊗ V_u1_su2 ← V_u1_su2 ⊗ V_u1_su2, false, (Float64, ComplexF64)),
        ("FermionParity ⊠ SU2", V_fp_su2 ⊗ V_fp_su2 ← V_fp_su2 ⊗ V_fp_su2, false, (Float64, ComplexF64)),
        ("U1 ⊠ Z2", V_u1_z2 ⊗ V_u1_z2 ← V_u1_z2 ⊗ V_u1_z2, true, (Float64, ComplexF64)),
    ]

    @testset "inner == weighted dot(flatstorage)" begin
        for (name, W, is_unique, eltypes) in test_cases
            @testset "$name ($T)" for T in eltypes
                x = randn(rng, T, W)
                y = randn(rng, T, W)
                fx = KrylovKit.flatstorage(x)
                fy = KrylovKit.flatstorage(y)
                @test fx === x.data
                @test fy === y.data
                @test KrylovKit.flatcompatible(x, y)

                w = KrylovKit.innerweights(x)
                if is_unique
                    @test w === nothing
                    @test inner(x, y) ≈ dot(fx, fy) rtol = (real(T) === Float32 ? 1.0f-5 : 1.0e-12)
                else
                    @test w isa Vector{real(T)}
                    @test length(w) == length(fx)
                    # Verify cache returns an independent copy (NB1)
                    w2 = KrylovKit.innerweights(y)
                    @test w2 == w
                    @test w2 !== w
                    w2[1] = zero(real(T))
                    @test KrylovKit.innerweights(y) == w
                    @test inner(x, y) ≈ dot(fx, w .* fy) rtol = (real(T) === Float32 ? 1.0f-5 : 1.0e-12)
                end

                M = KrylovKit.flatalloc(x, 3)
                @test M isa Matrix{T}
                @test size(M) == (length(fx), 3)
                if !is_unique
                    @test iszero(M)
                end
            end
        end
    end

    @testset "flatcompatible and fallback types" begin
        t_u1 = randn(rng, ComplexF64, V_u1 ⊗ V_u1 ← V_u1 ⊗ V_u1)
        t_u1_real = randn(rng, Float64, V_u1 ⊗ V_u1 ← V_u1 ⊗ V_u1)
        t_u1_other = randn(rng, ComplexF64, V_u1 ← V_u1)
        @test !KrylovKit.flatcompatible(t_u1, t_u1_real)
        @test !KrylovKit.flatcompatible(t_u1, t_u1_other)
        @test !KrylovKit.flatcompatible(t_u1, t_u1.data)
        @test !KrylovKit.flatcompatible(t_u1.data, t_u1)

        # AdjointTensorMap, DiagonalTensorMap, BraidingTensor, NoInnerProduct -> fallback
        adj_t = t_u1'
        @test KrylovKit.flatstorage(adj_t) === nothing
        @test KrylovKit.allocate_basis(StridedBasisSpec(), adj_t, 4) isa KrylovKit.OrthonormalBasis

        diag_t = DiagonalTensorMap(randn(rng, 3), ComplexSpace(3))
        @test KrylovKit.flatstorage(diag_t) === nothing
        @test KrylovKit.allocate_basis(StridedBasisSpec(), diag_t, 4) isa KrylovKit.OrthonormalBasis

        braid_t = BraidingTensor(ComplexSpace(2), ComplexSpace(2))
        @test KrylovKit.flatstorage(braid_t) === nothing
        @test KrylovKit.allocate_basis(StridedBasisSpec(), braid_t, 4) isa KrylovKit.OrthonormalBasis

        V_gen = GeneralSpace{ℂ}(3)
        t_gen = randn(rng, ComplexF64, V_gen ← V_gen)
        @test InnerProductStyle(t_gen) === NoInnerProduct()
        @test KrylovKit.flatstorage(t_gen) === nothing
        @test !KrylovKit.flatcompatible(t_gen, t_gen)
        @test KrylovKit.innerweights(t_gen) === nothing
        @test KrylovKit.allocate_basis(StridedBasisSpec(), t_gen, 4) isa KrylovKit.OrthonormalBasis
    end

    @testset "wrapflat round-trip, permute/transpose, and offset hazard rejection" begin
        for (name, W) in [
            ("U1Irrep", V_u1 ⊗ V_u1 ← V_u1 ⊗ V_u1),
            ("SU2Irrep", V_su2 ⊗ V_su2 ← V_su2 ⊗ V_su2),
        ]
            @testset "$name" begin
                ts = [randn(rng, ComplexF64, W) for _ in 1:4]
                proto = ts[1]
                b = KrylovKit.allocate_basis(StridedBasisSpec(), proto, 4)
                @test b isa KrylovKit.StridedBasis
                for t in ts
                    push!(b, t)
                end

                p_perm = ((2, 1), (4, 3))
                p_trans = ((3, 1), (4, 2))
                perm1 = permute(ts[1], p_perm)
                trans1 = transpose(ts[1], p_trans)

                for j in 1:4
                    bj = b[j]
                    @static if VERSION >= v"1.11"
                        @test Base.memoryrefoffset(bj.data.ref) == 1
                    end
                    @test bj == ts[j]
                    pj = permute(bj, p_perm)
                    tj = transpose(bj, p_trans)
                    @test pj ≈ permute(ts[j], p_perm) rtol = 1.0e-12
                    @test tj ≈ transpose(ts[j], p_trans) rtol = 1.0e-12
                    if j >= 2
                        # Must not alias column 1 (TensorKit StridedSubblocks offset hazard)
                        @test !(pj ≈ perm1)
                        @test !(tj ≈ trans1)
                    end
                end

                # SubArray rejection
                M = randn(rng, ComplexF64, length(proto.data), 3)
                @test_throws ArgumentError KrylovKit.wrapflat(proto, view(M, :, 2))
                @test_throws ArgumentError KrylovKit.wrapflat(proto, view(M, :, 1))

                # Nonzero-offset Vector rejection on Julia >= 1.11
                @static if VERSION >= v"1.11"
                    n = length(proto.data)
                    bigv = randn(rng, ComplexF64, n + 3)
                    offvec = Base.wrap(Array, memoryref(bigv.ref, 2), (n,))
                    @test Base.memoryrefoffset(offvec.ref) == 2
                    @test_throws ArgumentError KrylovKit.wrapflat(proto, offvec)
                end

                # Eltype and length mismatch rejection
                @test_throws ArgumentError KrylovKit.wrapflat(proto, zeros(Float64, length(proto.data)))
                @test_throws DimensionMismatch KrylovKit.wrapflat(proto, zeros(ComplexF64, length(proto.data) + 1))
            end
        end
    end

    @testset "Threaded innerweights cache consistency" begin
        W_su2 = V_su2 ⊗ V_su2 ← V_su2 ⊗ V_su2
        W_fib = V_fib ⊗ V_fib ← V_fib ⊗ V_fib
        t_su2 = randn(rng, ComplexF64, W_su2)
        t_fib = randn(rng, Float64, W_fib)
        ref_su2 = KrylovKit.innerweights(t_su2)
        ref_fib = KrylovKit.innerweights(t_fib)
        ntasks = 16
        results_su2 = Vector{Vector{Float64}}(undef, ntasks)
        results_fib = Vector{Vector{Float64}}(undef, ntasks)
        Threads.@threads for i in 1:ntasks
            results_su2[i] = KrylovKit.innerweights(t_su2)
            results_fib[i] = KrylovKit.innerweights(t_fib)
        end
        for i in 1:ntasks
            @test results_su2[i] == ref_su2
            @test results_fib[i] == ref_fib
        end
    end

    @testset "KrylovKit solvers with StridedBasisSpec vs default" begin
        for (name, V) in [
            ("U1Irrep", U1Space(-1 => 1, 0 => 2, 1 => 1)),
            ("SU2Irrep", SU2Space(0 => 2, 1 // 2 => 2)),
            ("FibonacciAnyon", Vect[FibonacciAnyon](:I => 2, :τ => 2)),
        ]
            @testset "$name ($T)" for T in (Float64, ComplexF64)
                W = V ⊗ V ← V ⊗ V
                H0 = randn(rng, T, W)
                H_left = (H0 + H0') / 2
                H1 = randn(rng, T, W)
                H_right = (H1 + H1') / 2
                herm_op = v -> H_left * v + v * H_right
                H_nonherm = randn(rng, T, W)
                H_nh_right = randn(rng, T, W)
                nh_op = v -> H_nonherm * v + v * H_nh_right
                x0 = randn(rng, T, W)
                rhs = randn(rng, T, W)

                # Hermitian eigsolve (CGS2 + MGS2)
                for orth in (ClassicalGramSchmidt2(), ModifiedGramSchmidt2())
                    vals_def, vecs_def, info_def = eigsolve(
                        herm_op, x0, 2, :SR;
                        ishermitian = true, orth = orth, tol = 1.0e-11, krylovdim = 25
                    )
                    vals_str, vecs_str, info_str = eigsolve(
                        herm_op, x0, 2, :SR;
                        ishermitian = true, orth = orth, tol = 1.0e-11, krylovdim = 25,
                        basis = StridedBasisSpec()
                    )
                    @test info_def.converged >= 2
                    @test info_str.converged >= 2
                    @test vals_str[1:2] ≈ vals_def[1:2] rtol = 1.0e-9
                    for i in 1:2
                        @test norm(herm_op(vecs_str[i]) - vals_str[i] * vecs_str[i]) < 1.0e-8
                        @test abs(inner(vecs_str[i], vecs_def[i])) ≈ 1.0 rtol = 1.0e-7
                    end
                end

                # Non-Hermitian eigsolve (Arnoldi)
                vals_nh_def, _, info_nh_def = eigsolve(
                    nh_op, x0, 2, :LM;
                    ishermitian = false, orth = ClassicalGramSchmidt2(),
                    tol = 1.0e-11, krylovdim = 25
                )
                vals_nh_str, _, info_nh_str = eigsolve(
                    nh_op, x0, 2, :LM;
                    ishermitian = false, orth = ClassicalGramSchmidt2(),
                    tol = 1.0e-11, krylovdim = 25, basis = StridedBasisSpec()
                )
                @test info_nh_def.converged >= 2
                @test info_nh_str.converged >= 2
                @test sort(abs.(vals_nh_str[1:2])) ≈ sort(abs.(vals_nh_def[1:2])) rtol = 1.0e-9

                # linsolve (GMRES with shift to ensure invertibility)
                shift = norm(H_nonherm) + 2.0
                linop = v -> shift * v + H_nonherm * v
                sol_def, linfo_def = linsolve(
                    linop, rhs; ishermitian = false, orth = ClassicalGramSchmidt2(),
                    tol = 1.0e-11, krylovdim = 25
                )
                sol_str, linfo_str = linsolve(
                    linop, rhs; ishermitian = false, orth = ClassicalGramSchmidt2(),
                    tol = 1.0e-11, krylovdim = 25, basis = StridedBasisSpec()
                )
                @test linfo_def.converged == 1
                @test linfo_str.converged == 1
                @test sol_str ≈ sol_def rtol = 1.0e-9

                # exponentiate
                dt = T <: Complex ? -0.2im : -0.2
                exp_def, einfo_def = exponentiate(
                    herm_op, dt, x0;
                    ishermitian = true, orth = ClassicalGramSchmidt2(),
                    tol = 1.0e-11, krylovdim = 20
                )
                exp_str, einfo_str = exponentiate(
                    herm_op, dt, x0;
                    ishermitian = true, orth = ClassicalGramSchmidt2(),
                    tol = 1.0e-11, krylovdim = 20, basis = StridedBasisSpec()
                )
                @test einfo_def.converged == 1
                @test einfo_str.converged == 1
                @test exp_str ≈ exp_def rtol = 1.0e-9

                # svdsolve (GKL)
                A_rect = randn(rng, T, W)
                f_svd = (v -> A_rect * v, u -> A_rect' * u)
                S_def, _, _, sinfo_def = svdsolve(
                    f_svd, x0, 2, :LR; orth = ClassicalGramSchmidt2(),
                    tol = 1.0e-11, krylovdim = 25
                )
                S_str, _, _, sinfo_str = svdsolve(
                    f_svd, x0, 2, :LR; orth = ClassicalGramSchmidt2(),
                    tol = 1.0e-11, krylovdim = 25, basis = StridedBasisSpec()
                )
                @test sinfo_def.converged >= 2
                @test sinfo_str.converged >= 2
                @test S_str[1:2] ≈ S_def[1:2] rtol = 1.0e-9
            end
        end
    end

    @testset "KrylovKit release! and _release_colview! no-op on CPU" begin
        function _alloc_release(x)
            KrylovKit.release!(x)
            return @allocated KrylovKit.release!(x)
        end
        function _alloc_release_colview(x)
            KrylovKit._release_colview!(x)
            return @allocated KrylovKit._release_colview!(x)
        end

        for (name, W) in [
            ("Trivial", V_triv ⊗ V_triv ← V_triv ⊗ V_triv),
            ("U1Irrep", V_u1 ⊗ V_u1 ← V_u1 ⊗ V_u1),
        ]
            @testset "$name" begin
                t = randn(rng, ComplexF64, W)
                orig = copy(t.data)
                @test KrylovKit.release!(t) === nothing
                @test KrylovKit._release_colview!(t) === nothing
                @test KrylovKit._releases_storage(t) === false
                @test t.data == orig
                @test _alloc_release(t) == 0
                @test _alloc_release_colview(t) == 0

                adj = t'
                @test KrylovKit.release!(adj) === nothing
                @test KrylovKit._release_colview!(adj) === nothing
                @test KrylovKit._releases_storage(adj) === false
                @test t.data == orig
                @test _alloc_release(adj) == 0
                @test _alloc_release_colview(adj) == 0

                b = KrylovKit.allocate_basis(StridedBasisSpec(), t, 4)
                push!(b, t)
                popped = pop!(b)
                KrylovKit.release_basis!(b)
                KrylovKit.release_basis!(b) # idempotent
                @test t.data == orig
                @test popped.data == orig
            end
        end
    end

    @testset "empty_caches! and cache_bytes for _WEIGHTS_CACHE" begin
        @test isdefined(TensorKit, :empty_caches!)
        @test isdefined(TensorKit, :cache_bytes)
        @test !Base.isexported(TensorKit, :empty_caches!)
        @test !Base.isexported(TensorKit, :cache_bytes)
        @static if VERSION >= v"1.11.0-DEV.469"
            @test Base.ispublic(TensorKit, :empty_caches!)
            @test Base.ispublic(TensorKit, :cache_bytes)
        end

        @test TensorKit.empty_caches!() === nothing
        @test TensorKit.cache_bytes(; weights_only = true) == 0
        @test isempty(KrylovKitExt._WEIGHTS_CACHE)
        @test KrylovKitExt._WEIGHTS_CACHE_BYTES[] == 0

        W_su2 = V_su2 ⊗ V_su2 ← V_su2 ⊗ V_su2
        x_f64 = randn(rng, Float64, W_su2)
        x_c64 = randn(rng, ComplexF64, W_su2)
        x_f32 = randn(rng, Float32, W_su2)
        w_f64 = KrylovKit.innerweights(x_f64)
        w_c64 = KrylovKit.innerweights(x_c64)
        w_f32 = KrylovKit.innerweights(x_f32)
        @test w_f64 == w_c64

        wb = TensorKit.cache_bytes(; weights_only = true)
        @test wb > 0
        @test wb == sizeof(w_f64) + sizeof(w_f32) # Float64 & ComplexF64 share Float64 entry
        @test wb == KrylovKitExt._WEIGHTS_CACHE_BYTES[]
        @test TensorKit.cache_bytes() >= wb

        # `weights_only = true` clears _WEIGHTS_CACHE without clearing MemoizationKit caches
        ss_cache = only(TensorKit.MemoizationKit.cache_info(TensorKit.sectorstructure)).second
        @test !isempty(ss_cache)
        @test TensorKit.empty_caches!(; weights_only = true) === nothing
        @test TensorKit.cache_bytes(; weights_only = true) == 0
        @test isempty(KrylovKitExt._WEIGHTS_CACHE)
        @test KrylovKitExt._WEIGHTS_CACHE_BYTES[] == 0
        @test !isempty(ss_cache)

        # Recomputing yields bit-identical weights
        w_f64_re = KrylovKit.innerweights(x_f64)
        w_f32_re = KrylovKit.innerweights(x_f32)
        @test length(w_f64_re) == length(w_f64)
        @test all(a === b for (a, b) in zip(w_f64_re, w_f64))
        @test all(a === b for (a, b) in zip(w_f32_re, w_f32))
        @test TensorKit.cache_bytes(; weights_only = true) == wb

        # `empty_globalcaches!()` also clears _WEIGHTS_CACHE and MemoizationKit caches
        @test TensorKit.empty_globalcaches!() === nothing
        @test TensorKit.cache_bytes(; weights_only = true) == 0
        @test isempty(KrylovKitExt._WEIGHTS_CACHE)
        @test isempty(ss_cache)

        # Thread-safety under concurrent reads and clears
        errors = Channel{Any}(16)
        tasks = [
            Threads.@spawn begin
                try
                    for i in 1:40
                        if iszero(i % 7)
                            TensorKit.empty_caches!(; weights_only = true)
                        elseif iszero(i % 5)
                            b = TensorKit.cache_bytes(; weights_only = true)
                            b >= 0 || error("negative cache bytes: $b")
                        else
                            wi = KrylovKit.innerweights(x_f64)
                            all(a === b for (a, b) in zip(wi, w_f64)) || error("weight mismatch")
                        end
                    end
                catch e
                    put!(errors, e)
                end
            end for _ in 1:4
        ]
        foreach(wait, tasks)
        @test isempty(errors)
        @test TensorKit.empty_caches!(; weights_only = true) === nothing
        @test TensorKit.cache_bytes(; weights_only = true) == 0

        # LRU eviction (evicts oldest single entry instead of cliff `empty!`)
        cap = KrylovKitExt._WEIGHTS_CACHE_MAX
        spaces = [let Vd = SU2Space(0 => 1, 1 // 2 => d); Vd ← Vd end for d in 1:(cap + 2)]
        for W in spaces[1:cap]
            KrylovKit.innerweights(TensorMap(zeros(Float64, dim(W)), W))
        end
        @test length(KrylovKitExt._WEIGHTS_CACHE) == cap
        # Touch spaces[1] so spaces[2] becomes the LRU entry
        KrylovKit.innerweights(TensorMap(zeros(Float64, dim(spaces[1])), spaces[1]))
        # Insert one more: only spaces[2] should be evicted, not the whole cache
        KrylovKit.innerweights(TensorMap(zeros(Float64, dim(spaces[cap + 1])), spaces[cap + 1]))
        @test length(KrylovKitExt._WEIGHTS_CACHE) == cap
        @test haskey(KrylovKitExt._WEIGHTS_CACHE, (spaces[1], Float64))
        @test !haskey(KrylovKitExt._WEIGHTS_CACHE, (spaces[2], Float64))
        @test haskey(KrylovKitExt._WEIGHTS_CACHE, (spaces[cap + 1], Float64))
        TensorKit.empty_caches!(; weights_only = true)
    end
end
