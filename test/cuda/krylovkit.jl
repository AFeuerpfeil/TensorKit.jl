using Adapt, CUDA
using Test
using Random
using LinearAlgebra
using TensorKit
using KrylovKit

const KrylovKitExt = Base.get_extension(TensorKit, :TensorKitKrylovKitExt)
const CUDAExt = Base.get_extension(TensorKit, :TensorKitCUDAExt)

@testset "TensorKitKrylovKitExt (CUDA)" begin
    @test KrylovKitExt !== nothing
    @test CUDAExt !== nothing

    rng = MersenneTwister(20260417)
    to_gpu = adapt(CuArray)

    V_triv = ComplexSpace(3)
    V_u1 = U1Space(-1 => 1, 0 => 2, 1 => 1)
    V_su2 = SU2Space(0 => 2, 1 // 2 => 2)

    @testset "GPU inner == weighted dot(flatstorage)" begin
        for (name, W, is_unique) in [
            ("Trivial", V_triv ⊗ V_triv ← V_triv ⊗ V_triv, true),
            ("U1Irrep", V_u1 ⊗ V_u1 ← V_u1 ⊗ V_u1, true),
            ("SU2Irrep", V_su2 ⊗ V_su2 ← V_su2 ⊗ V_su2, false),
        ]
            @testset "$name ($T)" for T in (Float32, ComplexF32, Float64, ComplexF64)
                x = to_gpu(randn(rng, T, W))
                y = to_gpu(randn(rng, T, W))
                fx = KrylovKit.flatstorage(x)
                fy = KrylovKit.flatstorage(y)
                @test fx === x.data
                @test fx isa CuVector{T}
                @test KrylovKit.flatcompatible(x, y)

                w = KrylovKit.innerweights(x)
                rtol = real(T) === Float32 ? 1.0f-4 : 1.0e-11
                if is_unique
                    @test w === nothing
                    @test inner(x, y) ≈ dot(fx, fy) rtol = rtol
                else
                    @test w isa CuVector{real(T)}
                    @test length(w) == length(fx)
                    @test inner(x, y) ≈ dot(fx, w .* fy) rtol = rtol
                end

                M = KrylovKit.flatalloc(x, 3)
                @test M isa CuMatrix{T}
                @test size(M) == (length(fx), 3)
            end
        end
    end

    @testset "GPU offset CuVector columns j=2,3: permute, transpose, inner" begin
        for (name, W) in [
            ("U1Irrep", V_u1 ⊗ V_u1 ← V_u1 ⊗ V_u1),
            ("SU2Irrep", V_su2 ⊗ V_su2 ← V_su2 ⊗ V_su2),
        ]
            @testset "$name" begin
                ts_cpu = [randn(rng, ComplexF64, W) for _ in 1:4]
                ts = [to_gpu(t) for t in ts_cpu]
                b = KrylovKit.allocate_basis(StridedBasisSpec(), ts[1], 4)
                @test b isa KrylovKit.StridedBasis
                @test b.data isa CuMatrix{ComplexF64}
                for t in ts
                    push!(b, t)
                end

                p_perm = ((2, 1), (4, 3))
                p_trans = ((3, 1), (4, 2))
                perm1 = Array(permute(ts[1], p_perm).data)
                trans1 = Array(transpose(ts[1], p_trans).data)

                for j in (1, 2, 3, 4)
                    bj = b[j]
                    @test bj.data isa CuVector{ComplexF64}
                    @test Array(bj.data) ≈ ts_cpu[j].data rtol = 1.0e-12

                    pj = permute(bj, p_perm)
                    tj = transpose(bj, p_trans)
                    @test Array(pj.data) ≈ permute(ts_cpu[j], p_perm).data rtol = 1.0e-12
                    @test Array(tj.data) ≈ transpose(ts_cpu[j], p_trans).data rtol = 1.0e-12
                    if j >= 2
                        @test !(Array(pj.data) ≈ perm1)
                        @test !(Array(tj.data) ≈ trans1)
                    end
                end

                @test inner(b[2], b[3]) ≈ inner(ts[2], ts[3]) rtol = 1.0e-12

                # pop! returns owned TensorMap not aliasing b.data
                popped = pop!(b)
                @test Array(popped.data) ≈ ts_cpu[4].data rtol = 1.0e-12
                push!(b, ts[1])
                @test Array(popped.data) ≈ ts_cpu[4].data rtol = 1.0e-12
            end
        end
    end

    @testset "GPU eigsolve and linsolve with StridedBasisSpec" begin
        for (name, V) in [
            ("U1Irrep", V_u1),
            ("SU2Irrep", V_su2),
        ]
            @testset "$name ($T)" for T in (Float64, ComplexF64)
                W = V ⊗ V ← V ⊗ V
                H0 = randn(rng, T, W)
                H_left = to_gpu((H0 + H0') / 2)
                H1 = randn(rng, T, W)
                H_right = to_gpu((H1 + H1') / 2)
                herm_op = v -> H_left * v + v * H_right
                H_nh_cpu = randn(rng, T, W)
                H_nh = to_gpu(H_nh_cpu)
                x0 = to_gpu(randn(rng, T, W))
                rhs = to_gpu(randn(rng, T, W))

                for orth in (ClassicalGramSchmidt2(), ModifiedGramSchmidt2())
                    vals_def, vecs_def, info_def = eigsolve(
                        herm_op, x0, 2, :SR;
                        ishermitian = true, orth = orth, tol = 1.0e-10, krylovdim = 25
                    )
                    vals_str, vecs_str, info_str = eigsolve(
                        herm_op, x0, 2, :SR;
                        ishermitian = true, orth = orth, tol = 1.0e-10, krylovdim = 25,
                        basis = StridedBasisSpec()
                    )
                    @test info_def.converged >= 2
                    @test info_str.converged >= 2
                    @test vals_str[1:2] ≈ vals_def[1:2] rtol = 1.0e-8
                    for i in 1:2
                        @test norm(herm_op(vecs_str[i]) - vals_str[i] * vecs_str[i]) < 1.0e-7
                        @test abs(inner(vecs_str[i], vecs_def[i])) ≈ 1.0 rtol = 1.0e-6
                    end
                end

                # GMRES linsolve on GPU
                shift = norm(H_nh_cpu) + 2.0
                linop = v -> shift * v + H_nh * v
                sol_def, linfo_def = linsolve(
                    linop, rhs; ishermitian = false, orth = ClassicalGramSchmidt2(),
                    tol = 1.0e-10, krylovdim = 25
                )
                sol_str, linfo_str = linsolve(
                    linop, rhs; ishermitian = false, orth = ClassicalGramSchmidt2(),
                    tol = 1.0e-10, krylovdim = 25, basis = StridedBasisSpec()
                )
                @test linfo_def.converged == 1
                @test linfo_str.converged == 1
                @test Array(sol_str.data) ≈ Array(sol_def.data) rtol = 1.0e-8
            end
        end
    end

    @testset "GPU release! and _release_colview! ownership guards" begin
        V_g = U1Space(-1 => 128, 0 => 256, 1 => 128)
        W_g = V_g ← V_g
        n_g = dim(W_g)

        # Warmup CUDA allocator before measuring used_memory
        let tw = TensorMap(CUDA.randn(ComplexF64, n_g), W_g)
            KrylovKit.release!(tw)
        end
        CUDA.synchronize()
        GC.gc(true)
        CUDA.reclaim()

        # 1. Owned CuTensorMap: _release_colview! is a no-op; release! frees immediately without GC
        t = TensorMap(CUDA.randn(ComplexF64, n_g), W_g)
        orig = Array(t.data)
        sz = sizeof(t.data)
        @test !t.data.data.freed && t.data.data.rc.count[] == 1
        @test KrylovKit._releases_storage(t) === true
        @test KrylovKit._release_colview!(t) === nothing
        @test !t.data.data.freed && t.data.data.rc.count[] == 1
        @test Array(t.data) == orig

        CUDA.synchronize()
        u0 = CUDA.used_memory()
        @test KrylovKit.release!(t) === nothing
        CUDA.synchronize()
        u1 = CUDA.used_memory()
        @test t.data.data.freed
        @test t.data.data.rc.count[] == 0
        @test Int64(u0) - Int64(u1) >= sz
        # Idempotent second calls
        @test KrylovKit.release!(t) === nothing
        @test KrylovKit._release_colview!(t) === nothing
        @test t.data.data.freed && t.data.data.rc.count[] == 0

        # 2. Aliased CuTensorMap (rc > 1 via live derived view): release! must be a no-op
        t_alias = TensorMap(CUDA.randn(ComplexF64, n_g), W_g)
        orig_a = Array(t_alias.data)
        alias_v = view(t_alias.data, :)
        @test t_alias.data.data.rc.count[] == 2
        @test KrylovKit.release!(t_alias) === nothing
        @test !t_alias.data.data.freed && t_alias.data.data.rc.count[] == 2
        @test Array(t_alias.data) == orig_a
        CUDA.unsafe_free!(alias_v)
        @test t_alias.data.data.rc.count[] == 1
        KrylovKit.release!(t_alias)
        @test t_alias.data.data.freed && t_alias.data.data.rc.count[] == 0

        # Also check aliasing via public `block(t, c)` (multi-derivation, rc >= 2)
        t_blk_alias = TensorMap(CUDA.randn(ComplexF64, n_g), W_g)
        orig_ba = Array(t_blk_alias.data)
        blk = block(t_blk_alias, U1Irrep(0))
        rc_with_blk = t_blk_alias.data.data.rc.count[]
        @test rc_with_blk >= 2
        @test KrylovKit.release!(t_blk_alias) === nothing
        @test !t_blk_alias.data.data.freed && t_blk_alias.data.data.rc.count[] == rc_with_blk
        @test Array(t_blk_alias.data) == orig_ba
        CUDA.unsafe_free!(blk)

        # 3. Partial-span and nonzero-offset derived CuVector slices:
        #    release! must be a no-op; _release_colview! drops only the derived view handles
        big = CUDA.randn(ComplexF64, 2 * n_g)
        orig_big = Array(big)
        v0 = view(big, 1:n_g)                 # offset == 0, sizeof < maxsize
        v1 = view(big, (n_g + 1):(2 * n_g))   # offset > 0, sizeof < maxsize
        t_s0 = TensorMap(v0, W_g)
        t_s1 = TensorMap(v1, W_g)
        @test big.data.rc.count[] == 3
        @test KrylovKit.release!(t_s0) === nothing
        @test KrylovKit.release!(t_s1) === nothing
        @test !t_s0.data.data.freed && !t_s1.data.data.freed && !big.data.freed
        @test big.data.rc.count[] == 3
        @test Array(big) == orig_big

        @test KrylovKit._release_colview!(t_s0) === nothing
        @test KrylovKit._release_colview!(t_s1) === nothing
        @test t_s0.data.data.freed && t_s1.data.data.freed
        @test !big.data.freed && big.data.rc.count[] == 1
        @test Array(big) == orig_big
        # Idempotent second _release_colview! does not over-decrement parent rc
        @test KrylovKit._release_colview!(t_s0) === nothing
        @test big.data.rc.count[] == 1
        CUDA.unsafe_free!(big)
        @test big.data.freed && big.data.rc.count[] == 0

        # 4. Zero-dimensional CuTensorMap (sizeof == 0): both hooks are safe no-ops
        W_empty = U1Space(0 => 1) ← U1Space(1 => 1)
        t_empty = TensorMap(CUDA.zeros(ComplexF64, 0), W_empty)
        @test sizeof(t_empty.data) == 0
        @test KrylovKit.release!(t_empty) === nothing
        @test KrylovKit._release_colview!(t_empty) === nothing

        # 5. AdjointTensorMap: explicit no-op (never frees an aliased parent)
        t_p = TensorMap(CUDA.randn(ComplexF64, n_g), W_g)
        orig_p = Array(t_p.data)
        t_adj = t_p'
        @test KrylovKit.release!(t_adj) === nothing
        @test KrylovKit._release_colview!(t_adj) === nothing
        @test KrylovKit._releases_storage(t_adj) === false
        @test !t_p.data.data.freed && t_p.data.data.rc.count[] == 1
        @test Array(t_p.data) == orig_p
        KrylovKit.release!(t_p)

        # Passing an AdjointTensorMap starting vector to eigsolve leaves its parent intact
        W_sq = ComplexSpace(8) ← ComplexSpace(8)
        H_sq_cpu = randn(rng, Float64, W_sq)
        H_sq = to_gpu((H_sq_cpu + H_sq_cpu') / 2)
        x0_adj_parent = to_gpu(randn(rng, Float64, W_sq))
        orig_x0_adj = Array(x0_adj_parent.data)
        vals_adj, vecs_adj, info_adj = eigsolve(
            v -> H_sq * v, x0_adj_parent', 1, :LR; ishermitian = true, tol = 1.0e-6, verbosity = 0
        )
        @test info_adj.converged >= 1
        @test norm(H_sq * vecs_adj[1] - vals_adj[1] * vecs_adj[1]) < 1.0e-5
        @test !x0_adj_parent.data.data.freed && x0_adj_parent.data.data.rc.count[] == 1
        @test Array(x0_adj_parent.data) == orig_x0_adj
        foreach(KrylovKit.release!, vecs_adj)
        foreach(KrylovKit.release!, info_adj.residual)
        KrylovKit.release!(x0_adj_parent)
        KrylovKit.release!(H_sq)
    end

    @testset "GPU StridedBasis release_basis! frees parent (rc == 0) without GC" begin
        for (name, W) in [
            ("Trivial", ComplexSpace(256) ← ComplexSpace(256)),
            ("U1Irrep", U1Space(-1 => 128, 0 => 256, 1 => 128) ← U1Space(-1 => 128, 0 => 256, 1 => 128)),
        ]
            @testset "$name (maxdim=$maxdim)" for maxdim in (1, 8)
                proto = TensorMap(CUDA.randn(ComplexF64, dim(W)), W)
                orig_proto = Array(proto.data)
                b = KrylovKit.allocate_basis(StridedBasisSpec(), proto, maxdim)
                @test b isa KrylovKit.StridedBasis
                @test b.data.data.rc.count[] == 1 + maxdim
                @test proto.data.data.rc.count[] == 1

                push!(b, proto)
                popped = pop!(b)
                @test popped.data.data.rc.count[] == 1

                # release! on column views must be a no-op
                KrylovKit.release!(b.colvecs[1])
                if maxdim >= 2
                    KrylovKit.release!(b.colvecs[2])
                end
                @test !b.data.data.freed
                @test b.data.data.rc.count[] == 1 + maxdim

                parent_mat = b.data
                col1_vec = b.colvecs[1].data
                sz_mat = sizeof(parent_mat)

                CUDA.synchronize()
                u_before = CUDA.used_memory()
                KrylovKit.release_basis!(b)
                KrylovKit.release_basis!(b) # idempotent
                CUDA.synchronize()
                u_after = CUDA.used_memory()

                @test col1_vec.data.freed
                @test parent_mat.data.freed
                @test parent_mat.data.rc.count[] == 0
                @test Int64(u_before) - Int64(u_after) >= sz_mat
                @test !proto.data.data.freed && proto.data.data.rc.count[] == 1
                @test Array(proto.data) == orig_proto
                @test !popped.data.data.freed && popped.data.data.rc.count[] == 1
                @test Array(popped.data) == orig_proto

                KrylovKit.release!(proto)
                KrylovKit.release!(popped)
            end
        end
    end

    @testset "GPU eigsolve & linsolve eager release without GC (Orthonormal & Strided)" begin
        # Left-multiplication operators on tall spaces (dim = 131_072 -> 2 MiB per ComplexF64 vector)
        # keep matvecs fast while making a krylovdim=16 basis (~32 MiB) unmistakable in used_memory.
        for (name, V_left, V_right) in [
            ("Trivial", ComplexSpace(64), ComplexSpace(2048)),
            ("U1Irrep", U1Space(-1 => 16, 0 => 32, 1 => 16), U1Space(-1 => 2048, 0 => 2048, 1 => 2048)),
        ]
            @testset "$name" begin
                W = V_left ← V_right
                # Build Hermitian operator with evenly spaced spectrum [1.0, ..., 7.3]
                # so Lanczos takes >12 steps (exercising basis fill + restarts) and converges cleanly.
                H_cpu = zeros(ComplexF64, V_left ← V_left)
                offset = 0
                for c in blocksectors(H_cpu)
                    blk = block(H_cpu, c)
                    m = size(blk, 1)
                    for i in 1:m
                        blk[i, i] = ComplexF64(1.0 + 0.1 * (offset + i - 1))
                    end
                    offset += m
                end
                R_cpu = randn(rng, ComplexF64, V_left ← V_left)
                H_cpu = H_cpu + 0.02 * ((R_cpu + R_cpu') / 2)
                λ_min_ref = minimum(minimum(real.(eigvals(Hermitian(block(H_cpu, c))))) for c in blocksectors(H_cpu))
                H_gpu = to_gpu(H_cpu)

                # Non-Hermitian invertible operator for GMRES (condition ~7 -> ~10-16 GMRES steps)
                R_nh = randn(rng, ComplexF64, V_left ← V_left)
                A_nh_gpu = to_gpu(H_cpu + 0.05 * R_nh)

                x0 = to_gpu(randn(rng, ComplexF64, W))
                orig_x0 = Array(x0.data)
                rhs = to_gpu(randn(rng, ComplexF64, W))
                orig_rhs = Array(rhs.data)
                x0_lin = to_gpu(zeros(ComplexF64, W))
                orig_x0_lin = Array(x0_lin.data)
                vec_bytes = sizeof(x0.data)

                @testset "$(nameof(typeof(basis_spec)))" for basis_spec in (OrthonormalBasisSpec(), StridedBasisSpec())
                    # Warmup JIT & cuBLAS handles before measuring CUDA.used_memory
                    let
                        _, vw, iw = eigsolve(
                            v -> H_gpu * v, x0, 1, :SR,
                            Lanczos(; krylovdim = 6, maxiter = 1, tol = 1.0e-2, verbosity = 0, basis = basis_spec)
                        )
                        sw, ilw = linsolve(
                            v -> A_nh_gpu * v, rhs, x0_lin,
                            GMRES(; krylovdim = 6, maxiter = 1, tol = 1.0e-2, verbosity = 0, basis = basis_spec)
                        )
                        foreach(KrylovKit.release!, vw)
                        foreach(KrylovKit.release!, iw.residual)
                        KrylovKit.release!(sw)
                        KrylovKit.release!(ilw.residual)
                    end
                    CUDA.synchronize()
                    GC.gc(true)
                    CUDA.reclaim()

                    # --- eigsolve (Lanczos) ---
                    peak_eig = Ref(UInt64(0))
                    eig_op = v -> begin
                        res = H_gpu * v
                        peak_eig[] = max(peak_eig[], CUDA.used_memory())
                        return res
                    end
                    CUDA.synchronize()
                    mem_before_eig = CUDA.used_memory()
                    vals, vecs, info = eigsolve(
                        eig_op, x0, 1, :SR,
                        Lanczos(; krylovdim = 16, maxiter = 12, tol = 1.0e-8, verbosity = 0, basis = basis_spec)
                    )
                    CUDA.synchronize()
                    mem_after_eig = CUDA.used_memory()

                    @test info.converged >= 1
                    @test vals[1] ≈ λ_min_ref rtol = 1.0e-6
                    res_eig = H_gpu * vecs[1] - vals[1] * vecs[1]
                    @test norm(res_eig) < 1.0e-6
                    KrylovKit.release!(res_eig)

                    # Intermediate basis & temporaries returned without GC
                    retained_eig = length(vecs) + length(info.residual)
                    @test Int64(peak_eig[]) - Int64(mem_after_eig) >= 8 * vec_bytes
                    @test Int64(mem_after_eig) - Int64(mem_before_eig) <= (retained_eig + 2) * vec_bytes

                    # Caller's x0 and returned vecs/residual remain live (rc == 1) and readable
                    @test !x0.data.data.freed && x0.data.data.rc.count[] == 1
                    @test Array(x0.data) == orig_x0
                    @test !vecs[1].data.data.freed && vecs[1].data.data.rc.count[] == 1
                    @test norm(vecs[1]) ≈ 1.0 rtol = 1.0e-6
                    @test !info.residual[1].data.data.freed && info.residual[1].data.data.rc.count[] == 1

                    foreach(KrylovKit.release!, vecs)
                    foreach(KrylovKit.release!, info.residual)

                    # --- linsolve (GMRES) ---
                    CUDA.synchronize()
                    GC.gc(true)
                    CUDA.reclaim()

                    peak_lin = Ref(UInt64(0))
                    lin_op = v -> begin
                        res = A_nh_gpu * v
                        peak_lin[] = max(peak_lin[], CUDA.used_memory())
                        return res
                    end
                    CUDA.synchronize()
                    mem_before_lin = CUDA.used_memory()
                    sol, linfo = linsolve(
                        lin_op, rhs, x0_lin,
                        GMRES(; krylovdim = 16, maxiter = 12, tol = 1.0e-8, verbosity = 0, basis = basis_spec)
                    )
                    CUDA.synchronize()
                    mem_after_lin = CUDA.used_memory()

                    @test linfo.converged == 1
                    res_lin = A_nh_gpu * sol - rhs
                    @test norm(res_lin) / norm(rhs) < 1.0e-6
                    KrylovKit.release!(res_lin)

                    # Intermediate basis & temporaries returned without GC
                    @test Int64(peak_lin[]) - Int64(mem_after_lin) >= 6 * vec_bytes
                    @test Int64(mem_after_lin) - Int64(mem_before_lin) <= 4 * vec_bytes

                    # Caller's rhs, x0_lin, and returned sol/residual remain live (rc == 1) and readable
                    @test !rhs.data.data.freed && rhs.data.data.rc.count[] == 1
                    @test Array(rhs.data) == orig_rhs
                    @test !x0_lin.data.data.freed && x0_lin.data.data.rc.count[] == 1
                    @test Array(x0_lin.data) == orig_x0_lin
                    @test !sol.data.data.freed && sol.data.data.rc.count[] == 1
                    @test isfinite(norm(sol))
                    @test !linfo.residual.data.data.freed && linfo.residual.data.data.rc.count[] == 1

                    KrylovKit.release!(sol)
                    KrylovKit.release!(linfo.residual)
                end

                KrylovKit.release!(H_gpu)
                KrylovKit.release!(A_nh_gpu)
                KrylovKit.release!(x0)
                KrylovKit.release!(rhs)
                KrylovKit.release!(x0_lin)
            end
        end
    end
end
