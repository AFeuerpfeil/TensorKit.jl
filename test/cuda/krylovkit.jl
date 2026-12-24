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
end
