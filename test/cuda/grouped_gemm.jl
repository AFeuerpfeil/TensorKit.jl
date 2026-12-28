using Adapt, Aqua, CUDA, cuTENSOR
using LinearAlgebra
using Random
using Test, TestExtras
using TensorKit
using TensorOperations: TensorOperations as TO, @tensor

const CUDAExt = Base.get_extension(TensorKit, :TensorKitCUDAExt)
@assert !isnothing(CUDAExt)
const CuTensorMap = getglobal(CUDAExt, :CuTensorMap)

const _CAPTURE_USES_MODE = :mode in Base.kwarg_decl(first(methods(CUDA.capture, Tuple{Function})))
function _gg_capture(f::Function, cap_stream::CUDA.CuStream, mode = CUDA.STREAM_CAPTURE_MODE_RELAXED)
    if _CAPTURE_USES_MODE
        return CUDA.capture(f; stream = cap_stream, mode, throw_error = false)
    end
    return CUDA.stream!(cap_stream) do
        CUDA.capture(f; flags = mode, throw_error = false)
    end
end

_gg_to_gpu(t::AbstractTensorMap) = adapt(CuArray, t)
_gg_to_host(t::AbstractTensorMap) = adapt(Array, t)
_gg_wide(::Type{T}) where {T} = T <: Complex ? ComplexF64 : Float64
_gg_wide_tm(t::TensorMap) = TensorMap(_gg_wide(scalartype(t)).(t.data), space(t))
_gg_wide_tm(t::TensorKit.AdjointTensorMap) = adjoint(_gg_wide_tm(parent(t)))
_gg_rand_tm(rng, ::Type{T}, W) where {T} = TensorMap(randn(rng, T, dim(W)), W)
_gg_alpha(::Type{T}) where {T} = T <: Complex ? T(1.25 - 0.5im) : T(1.25)
_gg_beta(::Type{T}) where {T} = T <: Complex ? T(-0.75 + 0.25im) : T(-0.75)

@timedtestset "CUDA Grouped GEMM" verbose = true begin
    rng = MersenneTwister(20261224)
    TF = ((false, false), (true, false), (false, true), (true, true))
    ctx = CUDAExt._cuda_ctx()
    cid = CUDAExt._gemm_ctx_id(ctx)

    @timedtestset "Zero ambiguities & piracies" begin
        hook_names = (
            :_dense_block_mul!, :_reclaim_gpu_gemm_caches!, :_unpin_gpu_gemm_stream!,
            :reclaim_gpu_gemm_caches!, :gemm_cache_bytes, :unpin_gpu_gemm_stream!,
            :gemm_ctx_id, :cuda_ctx_isvalid, :gemm_stream_id, :is_gemm_capturing,
            :gemm_device_id, :with_gemm_dev, :with_valid_ctx, :collect_valid_ctxs!,
            :sync_context!, :is_stream_live, :alloc_on_helper_stream,
            :ensure_gemm_scalars_seeded!, :gemm_scalar_ref, :raw_cu_ptr,
            :cu_buffers_overlap, :safe_unsafe_free!, :upload_uncached, :raw_device_vec,
            :get_ptr_scratch, :release_ptr_scratch!, :lookup_gemm_plan, :cache_gemm_plan!,
            :build_gemm_plan, :execute_gemm_plan!, :release_gemm_plan!, :free_gemm_plan!,
            :get_dense_mul_plan,
        )
        ambs = Test.detect_ambiguities(TensorKit, CUDAExt)
        gg_ambs = filter(ambs) do (m1, m2)
            (m1.module === CUDAExt || m2.module === CUDAExt) &&
                (m1.name in hook_names || m2.name in hook_names || m1.name in (:hash, :isequal))
        end
        @test isempty(gg_ambs)
        @test isempty(filter(p -> p[1].name === :_dense_block_mul! || p[2].name === :_dense_block_mul!, ambs))
        Aqua.test_piracies(TensorKit)
    end

    @timedtestset "CUDA adapter & blockview protocol" begin
        @test TensorKit.cuda_ctx() === ctx
        @test TensorKit.cuda_ctx_id() == cid && cid != UInt(0)
        @test TensorKit.gemm_ctx_id(ctx) == cid
        @test TensorKit.cuda_ctx_isvalid(ctx)
        @test TensorKit.gemm_stream_id(CUDA.stream()) == TensorKit.cuda_stream_id()
        @test !TensorKit.is_gemm_capturing()
        @test TensorKit.with_valid_ctx(() -> 42, ctx) == 42
        @test TensorKit.alloc_on_helper_stream(() -> 7, ctx) == 7
        dvec = TensorKit.upload_uncached(CuVector, Float32[1, 2, 3])
        @test dvec isa CuVector{Float32} && Array(dvec) == Float32[1, 2, 3]
        @test TensorKit.gemm_device_id(dvec) == Int(CUDA.deviceid(CUDA.device(dvec)))
        @test TensorKit.with_gemm_dev(() -> 11, dvec) == 11
        @test TensorKit.with_gemm_dev(() -> 13, CUDA.device(dvec)) == 13
        @test TensorKit.raw_device_vec(dvec) isa CUDA.CuDeviceArray
        @test !TensorKit.cu_buffers_overlap(dvec, TensorKit.upload_uncached(CuVector, Float32[4, 5]))
        @test TensorKit.cu_buffers_overlap(dvec, dvec)
        TensorKit.safe_unsafe_free!(dvec)
        @test TensorKit.cache_bytes(; device_only = true, gemm = true) ==
            TensorKit.cache_bytes(; device_only = true, gemm = false) + TensorKit.gemm_cache_bytes()

        V = U1Space(0 => 3, 1 => 2)
        dA = _gg_to_gpu(_gg_rand_tm(rng, Float32, V ← V))
        @test TensorKit.blockview_releasable(dA)
        @test TensorKit.blockview_releasable(adjoint(dA))
        seen = 0
        TensorKit.foreachblockview(dA, adjoint(dA)) do _, (b1, b2)
            seen += 1
            @test size(b1) == size(b2)
        end
        @test seen == length(blocksectors(dA))
        c0 = first(blocksectors(dA))
        got = TensorKit.with_blockviews(c0, dA) do _, (b,)
            size(b)
        end
        @test got == size(block(dA, c0))

        # Releasability & zero-leak refcounting across all CUDA storage types
        @timedtestset "Blockview releasability across CUDA storage types" begin
            Vd = U1Space(0 => 4, 1 => 3, -1 => 2)
            for (T, M) in (
                    (Float32, CUDA.DeviceMemory),
                    (ComplexF32, CUDA.UnifiedMemory),
                    (ComplexF64, CUDA.HostMemory),
                )
                A = CuVector{T, M}
                tm = TensorMap(adapt(A, randn(rng, T, dim(Vd ← Vd))), Vd ← Vd)
                dm = DiagonalTensorMap(adapt(A, randn(rng, T, reduceddim(Vd))), Vd)
                sv = TensorKit.SectorVector(
                    adapt(A, randn(rng, T, reduceddim(Vd))),
                    TensorKit.diagonalblockstructure(Vd ← Vd),
                )
                for obj in (tm, adjoint(tm), dm, sv)
                    @test TensorKit.blockview_releasable(obj)
                end
                @test tm.data.data.rc.count[] == 1
                @test dm.data.data.rc.count[] == 1
                @test sv.data.data.rc.count[] == 1

                TensorKit.foreachblockview(tm, adjoint(tm), dm) do _, (b1, b2, b3)
                    @test size(b1) == size(b2) == size(b3)
                end
                TensorKit.foreachblockview(sv) do _, (bsv,)
                    @test length(bsv) >= 0
                end
                TensorKit.with_blockviews(U1Irrep(0), tm, dm) do _, (b1, b2)
                    @test size(b1) == size(b2)
                end
                b0 = TensorKit.blockview(tm, U1Irrep(0))
                try
                    @test size(b0) == (4, 4)
                finally
                    TensorKit.release_blockview!(b0)
                end
                @test tm.data.data.rc.count[] == 1
                @test dm.data.data.rc.count[] == 1
                @test sv.data.data.rc.count[] == 1

                CUDA.unsafe_free!(tm.data)
                CUDA.unsafe_free!(dm.data)
                CUDA.unsafe_free!(sv.data)
                @test tm.data.data.rc.count[] == 0
                @test dm.data.data.rc.count[] == 0
                @test sv.data.data.rc.count[] == 0
            end

            # Derived `view` of a `CuVector` returns a refcounted `CuVector` (not a `SubArray`):
            # blockviews are releasable and `foreachblockview` must not leak refcounts.
            backing = CuVector{ComplexF32, CUDA.DeviceMemory}(randn(rng, ComplexF32, dim(Vd ← Vd) + 4))
            tm_sub = TensorMap(view(backing, 1:dim(Vd ← Vd)), Vd ← Vd)
            @test tm_sub.data isa CuVector{ComplexF32, CUDA.DeviceMemory}
            @test TensorKit.blockview_releasable(tm_sub)
            @test backing.data.rc.count[] == 2
            TensorKit.foreachblockview(tm_sub) do _, (b,)
                @test size(b, 1) == size(b, 2)
            end
            @test backing.data.rc.count[] == 2
            CUDA.unsafe_free!(tm_sub.data)
            @test backing.data.rc.count[] == 1
            CUDA.unsafe_free!(backing)
            @test backing.data.rc.count[] == 0
        end
    end

    @timedtestset "mul! & @tensor parity across symmetries and dtypes" begin
        space_cases = (
            ("Trivial", ℂ^19, ℂ^23, ℂ^17),
            ("U1Irrep", U1Space(-2 => 5, -1 => 17, 0 => 31, 1 => 13, 2 => 7),
                U1Space(-2 => 3, -1 => 19, 0 => 29, 1 => 11, 2 => 9),
                U1Space(-2 => 7, -1 => 13, 0 => 23, 1 => 17, 2 => 5)),
            ("SU2Irrep", SU2Space(0 => 5, 1 // 2 => 9, 1 => 13, 3 // 2 => 3),
                SU2Space(0 => 7, 1 // 2 => 11, 1 => 9, 3 // 2 => 5),
                SU2Space(0 => 9, 1 // 2 => 7, 1 => 11, 3 // 2 => 4)),
            ("FermionParity", Vect[FermionParity](0 => 19, 1 => 17),
                Vect[FermionParity](0 => 23, 1 => 13),
                Vect[FermionParity](0 => 11, 1 => 29)),
        )
        for (lbl, Vm, Vk, Vn) in space_cases
            @timedtestset "$lbl" begin
                for T in (Float32, ComplexF32, Float64, ComplexF64)
                    tol = real(T) === Float32 ? 2.0e-4 : 1.0e-11
                    α = _gg_alpha(T)
                    for (adjA, adjB) in TF
                        hA0 = _gg_rand_tm(rng, T, adjA ? (Vk ← Vm) : (Vm ← Vk))
                        hB0 = _gg_rand_tm(rng, T, adjB ? (Vn ← Vk) : (Vk ← Vn))
                        hA = adjA ? adjoint(hA0) : hA0
                        hB = adjB ? adjoint(hB0) : hB0
                        dA = _gg_to_gpu(hA)
                        dB = _gg_to_gpu(hB)

                        for β in (zero(T), one(T), _gg_beta(T))
                            hC = iszero(β) ? TensorMap(fill(T(NaN), dim(Vm ← Vn)), Vm ← Vn) :
                                _gg_rand_tm(rng, T, Vm ← Vn)
                            dC = _gg_to_gpu(hC)
                            mul!(dC, dA, dB, α, β)
                            ref = mul!(_gg_wide_tm(hC), _gg_wide_tm(hA), _gg_wide_tm(hB), _gg_wide(T)(α), _gg_wide(T)(β))
                            out = _gg_to_host(dC)
                            @test all(isfinite, out.data)
                            @test norm(out - ref) <= tol * max(norm(ref), 1.0)
                        end
                    end

                    # AdjointTensorMap destination
                    hA = _gg_rand_tm(rng, T, Vm ← Vk)
                    hB = _gg_rand_tm(rng, T, Vk ← Vn)
                    hCp = _gg_rand_tm(rng, T, Vn ← Vm)
                    dCp = _gg_to_gpu(hCp)
                    β = _gg_beta(T)
                    mul!(adjoint(dCp), _gg_to_gpu(hA), _gg_to_gpu(hB), α, β)
                    ref_adj = mul!(adjoint(_gg_wide_tm(hCp)), _gg_wide_tm(hA), _gg_wide_tm(hB), _gg_wide(T)(α), _gg_wide(T)(β))
                    @test norm(_gg_to_host(adjoint(dCp)) - ref_adj) <= tol * max(norm(ref_adj), 1.0)

                    # Multi-leg tensorcontract! & @tensor (exercises _blas_contract! -> _dense_block_mul!)
                    if T === Float32 || T === ComplexF32
                        V1, V2, V3 = Vm, Vk, Vn
                        tA = _gg_rand_tm(rng, T, V1 ⊗ V2 ← V2)
                        tB = _gg_rand_tm(rng, T, V2 ← V3)
                        tC = _gg_rand_tm(rng, T, V1 ⊗ V2 ← V3)
                        dtC = _gg_to_gpu(tC)
                        dtA, dtB = _gg_to_gpu(tA), _gg_to_gpu(tB)
                        TO.tensorcontract!(dtC, dtA, ((1, 2), (3,)), false, dtB, ((1,), (2,)), false, ((1, 2), (3,)), α, β)
                        htC = _gg_wide_tm(tC)
                        htA, htB = _gg_wide_tm(tA), _gg_wide_tm(tB)
                        αw, βw = _gg_wide(T)(α), _gg_wide(T)(β)
                        TO.tensorcontract!(htC, htA, ((1, 2), (3,)), false, htB, ((1,), (2,)), false, ((1, 2), (3,)), αw, βw)
                        @test norm(_gg_to_host(dtC) - htC) <= tol * max(norm(htC), 1.0)

                        # Permuted multi-leg @tensor contraction (copyC path in _blas_contract!)
                        @tensor dtP[j, l; i] := α * dtA[i, j; k] * dtB[k; l]
                        @tensor htP[j, l; i] := αw * htA[i, j; k] * htB[k; l]
                        @test norm(_gg_to_host(dtP) - htP) <= tol * max(norm(htP), 1.0)
                    end
                end
            end
        end
    end

    @timedtestset "Unmatched / k == 0 sectors, aliasing, mixed precision & cache key identity" begin
        Vm = U1Space(-2 => 5, -1 => 7, 0 => 9, 1 => 11)
        Vk = U1Space(0 => 6, 3 => 4)  # sectors -2, -1, 1 missing (unmatched); sector 3 absent from C
        Vn = U1Space(-2 => 4, -1 => 8, 0 => 10, 1 => 6)
        for T in (Float32, ComplexF32, Float64, ComplexF64)
            tol = real(T) === Float32 ? 2.0e-4 : 1.0e-11
            hA = _gg_rand_tm(rng, T, Vm ← Vk)
            hB = _gg_rand_tm(rng, T, Vk ← Vn)
            dA, dB = _gg_to_gpu(hA), _gg_to_gpu(hB)
            α = _gg_alpha(T)
            for β in (zero(T), one(T), _gg_beta(T))
                hC = iszero(β) ? TensorMap(fill(T(NaN), dim(Vm ← Vn)), Vm ← Vn) :
                    _gg_rand_tm(rng, T, Vm ← Vn)
                dC = _gg_to_gpu(hC)
                mul!(dC, dA, dB, α, β)
                ref = mul!(_gg_wide_tm(hC), _gg_wide_tm(hA), _gg_wide_tm(hB), _gg_wide(T)(α), _gg_wide(T)(β))
                out = _gg_to_host(dC)
                @test all(isfinite, out.data)
                @test norm(out - ref) <= tol * max(norm(ref), 1.0)
            end
        end

        # All-empty intermediate space (k == 0 everywhere, empty dataA/dataB)
        Vempty = U1Space()
        dAe = _gg_to_gpu(_gg_rand_tm(rng, Float32, Vm ← Vempty))
        dBe = _gg_to_gpu(_gg_rand_tm(rng, Float32, Vempty ← Vn))
        dCe = _gg_to_gpu(TensorMap(fill(Float32(NaN), dim(Vm ← Vn)), Vm ← Vn))
        mul!(dCe, dAe, dBe, 1.0f0, 0.0f0)
        @test all(iszero, Array(dCe.data))

        # Empty destination (no-op)
        dC0 = _gg_to_gpu(_gg_rand_tm(rng, Float32, Vempty ← Vempty))
        dA0 = _gg_to_gpu(_gg_rand_tm(rng, Float32, Vempty ← Vk))
        dB0 = _gg_to_gpu(_gg_rand_tm(rng, Float32, Vk ← Vempty))
        mul!(dC0, dA0, dB0, 1.0f0, 0.0f0)
        @test isempty(dC0.data)

        # Aliasing rejected cleanly
        Vs = U1Space(0 => 8, 1 => 6)
        dS = _gg_to_gpu(_gg_rand_tm(rng, Float32, Vs ← Vs))
        dT = _gg_to_gpu(_gg_rand_tm(rng, Float32, Vs ← Vs))
        @test_throws ArgumentError mul!(dS, dS, dT)
        @test_throws ArgumentError mul!(dS, dT, dS)

        # Mixed precision falls through cleanly to generic `_dense_block_mul!`
        hAf = _gg_rand_tm(rng, Float32, Vs ← Vs)
        hBc = _gg_rand_tm(rng, ComplexF32, Vs ← Vs)
        hCc = _gg_rand_tm(rng, ComplexF32, Vs ← Vs)
        dCc = _gg_to_gpu(hCc)
        mul!(dCc, _gg_to_gpu(hAf), _gg_to_gpu(hBc), ComplexF32(1.0 + 0.5im), ComplexF32(0.25))
        ref_mp = mul!(copy(hCc), hAf, hBc, ComplexF32(1.0 + 0.5im), ComplexF32(0.25))
        @test norm(_gg_to_host(dCc) - ref_mp) <= 2.0e-4 * max(norm(ref_mp), 1.0)

        # `_DenseGemmKey` hits across repeated `blockstructure(W)` calls (including `Trivial`,
        # where `blocksectors(W)` returns a fresh `OneOrNoneIterator` every call).
        WA, WB, WC = Vm ← Vk, Vk ← Vn, Vm ← Vn
        k1 = CUDAExt._make_dense_gemm_key(
            TensorKit.blockstructure(WA), TensorKit.blockstructure(WB), TensorKit.blockstructure(WC),
            false, false, Float32, cid,
        )
        k2 = CUDAExt._make_dense_gemm_key(
            TensorKit.blockstructure(WA), TensorKit.blockstructure(WB), TensorKit.blockstructure(WC),
            false, false, Float32, cid,
        )
        @test isequal(k1, k2) && hash(k1) == hash(k2)

        WtA, WtB, WtC = ℂ^19 ← ℂ^23, ℂ^23 ← ℂ^17, ℂ^19 ← ℂ^17
        kt1 = CUDAExt._make_dense_gemm_key(
            TensorKit.blockstructure(WtA), TensorKit.blockstructure(WtB), TensorKit.blockstructure(WtC),
            false, false, ComplexF32, cid,
        )
        kt2 = CUDAExt._make_dense_gemm_key(
            TensorKit.blockstructure(WtA), TensorKit.blockstructure(WtB), TensorKit.blockstructure(WtC),
            false, false, ComplexF32, cid,
        )
        @test isequal(kt1, kt2) && hash(kt1) == hash(kt2)

        # Distinct `Trivial` `HomSpace`s with identical flattened `(m, n)` share the same key
        kt3 = CUDAExt._make_dense_gemm_key(
            TensorKit.blockstructure(ℂ^2 ⊗ ℂ^3 ← ℂ^4), TensorKit.blockstructure(ℂ^4 ← ℂ^6),
            TensorKit.blockstructure(ℂ^2 ⊗ ℂ^3 ← ℂ^6), false, false, Float32, cid,
        )
        kt4 = CUDAExt._make_dense_gemm_key(
            TensorKit.blockstructure(ℂ^6 ← ℂ^4), TensorKit.blockstructure(ℂ^4 ← ℂ^2 ⊗ ℂ^3),
            TensorKit.blockstructure(ℂ^6 ← ℂ^2 ⊗ ℂ^3), false, false, Float32, cid,
        )
        @test isequal(kt3, kt4) && hash(kt3) == hash(kt4)
        @test CUDAExt._bs_identity(TensorKit.blockstructure(ℂ^0 ← ℂ^0)) == ((Trivial, nothing), nothing)
    end

    @timedtestset "Plan routing, singles, buckets, padded tiles & Int64 offsets" begin
        function _layout(shapes, tA::Bool, tB::Bool; pad::Int = 0)
            descs, oA, oB, oC = CUDAExt.GemmBlockDesc[], 0, 0, 0
            for (m, n, k) in shapes
                lda = max(1, (tA ? k : m) + pad)
                ldb = max(1, (tB ? n : k) + pad)
                ldc = max(1, m + pad)
                push!(
                    descs,
                    CUDAExt.GemmBlockDesc(
                        Int64(oA), Int64(oB), Int64(oC),
                        Int32(m), Int32(n), Int32(k),
                        Int32(lda), Int32(ldb), Int32(ldc),
                    ),
                )
                oA += lda * (tA ? m : k)
                oB += ldb * (tB ? k : n)
                oC += ldc * n
            end
            return descs, max(oA, 1), max(oB, 1), max(oC, 1)
        end
        function _ref_exec(hC, hA, hB, descs, α, β, tA::Bool, tB::Bool)
            W = _gg_wide(eltype(hC))
            C, A, B, mask = W.(hC), W.(hA), W.(hB), falses(length(hC))
            for d in descs
                m, n, k = Int(d.m), Int(d.n), Int(d.k)
                (m == 0 || n == 0) && continue
                lda, ldb, ldc = Int(d.lda), Int(d.ldb), Int(d.ldc)
                opA = W[tA ? conj(A[d.offA + p + (i - 1) * lda]) : A[d.offA + i + (p - 1) * lda] for i in 1:m, p in 1:k]
                opB = W[tB ? conj(B[d.offB + j + (p - 1) * ldb]) : B[d.offB + p + (j - 1) * ldb] for p in 1:k, j in 1:n]
                P = opA * opB
                for j in 1:n, i in 1:m
                    idx = d.offC + i + (j - 1) * ldc
                    C[idx] = iszero(β) ? W(α) * P[i, j] : W(α) * P[i, j] + W(β) * C[idx]
                    mask[idx] = true
                end
            end
            return C, mask
        end
        function _check_plan(::Type{T}, shapes, tA::Bool, tB::Bool, α::T, β::T; pad::Int = 0) where {T}
            descs, nA, nB, nC = _layout(shapes, tA, tB; pad)
            hA, hB = randn(rng, T, nA), randn(rng, T, nB)
            hC = iszero(β) ? fill(T(NaN), nC) : randn(rng, T, nC)
            plan = CUDAExt._build_gemm_plan(descs, ctx)
            dA, dB, dC = CuVector(hA), CuVector(hB), CuVector(hC)
            CUDAExt._execute_gemm_plan!(plan, dC, dA, dB, α, β, tA, tB)
            out = Array(dC)
            ref, mask = _ref_exec(hC, hA, hB, descs, α, β, tA, tB)
            tol = real(T) === Float32 ? 1.0e-4 : 1.0e-11
            ok = all(isfinite, out[mask]) &&
                norm(out[mask] - ref[mask]) <= tol * max(norm(ref[mask]), 1.0) &&
                isequal(out[.!mask], hC[.!mask])
            CUDAExt._free_gemm_plan!(plan)
            return ok
        end

        TensorKit._reclaim_gpu_gemm_caches!(; include_pinned = true)
        route_shapes = [
            (100, 100, 100), (80, 90, 70), (80, 90, 70),
            (72, 72, 72), (72, 72, 72), (72, 72, 72), (16, 16, 16),
        ]
        p_route = CUDAExt._build_gemm_plan(first(_layout(route_shapes, false, false)), ctx)
        @test length(p_route.singles) == 3
        @test Set((Int(d.m), Int(d.n), Int(d.k)) for d in p_route.singles) == Set([(100, 100, 100), (80, 90, 70)])
        @test length(p_route.buckets) == 1 && p_route.buckets[1].count == 3 && p_route.buckets[1].start_idx == 1
        @test p_route.large_descs !== nothing && length(p_route.large_descs) == 3
        @test p_route.small_descs !== nothing && p_route.zero_descs === nothing
        @test p_route.max_dim == 100
        CUDAExt._free_gemm_plan!(p_route)

        p_empty = TensorKit.build_gemm_plan(TensorKit.GemmBlockDesc[], ctx)
        @test p_empty isa TensorKit.AbstractGemmPlan
        @test isempty(p_empty.singles) && isempty(p_empty.buckets) && p_empty.max_dim == 0
        TensorKit.execute_gemm_plan!(
            p_empty, CuVector{Float32}(undef, 1), CuVector{Float32}(undef, 1), CuVector{Float32}(undef, 1),
            1.0f0, 0.0f0, false, false,
        )
        TensorKit.free_gemm_plan!(p_empty)

        # Singles-only: parity across all dtypes/transposes, no pointer scratch allocated
        singles_shapes = [(96, 80, 72), (70, 90, 100), (70, 90, 100)]
        for T in (Float32, ComplexF32, Float64, ComplexF64), (tA, tB) in TF, β in (zero(T), _gg_beta(T))
            @test _check_plan(T, singles_shapes, tA, tB, _gg_alpha(T), β; pad = 5)
        end
        @test isempty(CUDAExt._TK_GEMM_PTR_SCRATCH)

        # Mixed zero + small + singles + batched buckets
        mixed_shapes = [
            (20, 18, 0), (17, 19, 23), (40, 64, 33),
            (96, 80, 72), (70, 90, 100), (70, 90, 100),
            (72, 72, 72), (72, 72, 72), (72, 72, 72),
        ]
        for T in (Float32, ComplexF32), (tA, tB) in TF, β in (zero(T), _gg_beta(T))
            @test _check_plan(T, mixed_shapes, tA, tB, _gg_alpha(T), β; pad = 3)
        end

        # Non-multiple-of-16 odd/prime small-tile shapes with padded strides
        edge_shapes = [(17, 19, 23), (33, 1, 17), (1, 35, 19), (64, 63, 61)]
        for T in (Float32, ComplexF32, ComplexF64), (tA, tB) in TF, β in (zero(T), _gg_beta(T)), pad in (0, 3)
            @test _check_plan(T, edge_shapes, tA, tB, _gg_alpha(T), β; pad)
        end

        # Int64 large-offset preservation (> 2^31) for singles
        big = CUDAExt.GemmBlockDesc(
            Int64(3_000_000_000), Int64(3_000_000_001), Int64(5_000_000_002),
            Int32(128), Int32(128), Int32(128), Int32(128), Int32(128), Int32(128),
        )
        p_big = CUDAExt._build_gemm_plan([big], ctx)
        @test p_big.large_descs === nothing && isempty(p_big.buckets) && length(p_big.singles) == 1
        @test p_big.singles[1].offA === Int64(3_000_000_000)
        @test p_big.singles[1].offB === Int64(3_000_000_001)
        @test p_big.singles[1].offC === Int64(5_000_000_002)

        # Singles-only CUDA graph capture on a fresh stream (no ptr scratch) + cold-scalar miss
        descs_s, nA, nB, nC = _layout(singles_shapes, true, true; pad = 2)
        hA, hB, hC = randn(rng, ComplexF32, nA), randn(rng, ComplexF32, nB), randn(rng, ComplexF32, nC)
        dA, dB, dC = CuVector(hA), CuVector(hB), CuVector(hC)
        plan_s = CUDAExt._build_gemm_plan(descs_s, ctx)
        αs, βs = ComplexF32(0.6 + 0.2im), ComplexF32(0.3 - 0.4im)
        s_s = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        CUDA.stream!(() -> CUDAExt._execute_gemm_plan!(plan_s, dC, dA, dB, αs, βs, true, true), s_s)
        CUDA.synchronize(s_s)
        @test !haskey(CUDAExt._TK_GEMM_PTR_SCRATCH, (cid, CUDAExt._gemm_stream_id(s_s)))
        g_s = _gg_capture(s_s) do
            CUDAExt._execute_gemm_plan!(plan_s, dC, dA, dB, αs, βs, true, true)
        end
        @test !isnothing(g_s)
        @test !haskey(CUDAExt._TK_GEMM_PTR_SCRATCH, (cid, CUDAExt._gemm_stream_id(s_s)))
        copyto!(dC, hC)
        exec_s = CUDA.instantiate(g_s)
        CUDA.launch(exec_s, CUDA.stream())
        CUDA.synchronize()
        ref_s, mask_s = _ref_exec(hC, hA, hB, descs_s, αs, βs, true, true)
        out_s = Array(dC)
        @test norm(out_s[mask_s] - ref_s[mask_s]) <= 1.0e-4 * max(norm(ref_s[mask_s]), 1.0)
        @test isequal(out_s[.!mask_s], hC[.!mask_s])
        finalize(exec_s)
        finalize(g_s)

        α_miss = ComplexF32(0.271828f0, 0.1f0)
        @test !haskey(CUDAExt._TK_GEMM_SCALAR_REFS, (cid, ComplexF32, α_miss))
        @test_throws ErrorException _gg_capture(s_s) do
            CUDAExt._execute_gemm_plan!(plan_s, dC, dA, dB, α_miss, βs, true, true)
        end
        @test !haskey(CUDAExt._TK_GEMM_SCALAR_REFS, (cid, ComplexF32, α_miss))
        TensorKit._unpin_gpu_gemm_stream!(s_s)
        CUDAExt._free_gemm_plan!(plan_s)

        # Batched + singles capture miss on unwarmed pointer scratch, then capture + replay
        descs_m, mA, mB, mC = _layout(mixed_shapes, true, false; pad = 1)
        hmA, hmB, hmC = randn(rng, Float32, mA), randn(rng, Float32, mB), randn(rng, Float32, mC)
        dmA, dmB, dmC = CuVector(hmA), CuVector(hmB), CuVector(hmC)
        plan_m = CUDAExt._build_gemm_plan(descs_m, ctx)
        αm, βm = 0.7f0, 0.45f0
        CUDAExt._execute_gemm_plan!(plan_m, dmC, dmA, dmB, αm, βm, true, false)
        CUDA.synchronize()
        s_m = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        @test !haskey(CUDAExt._TK_GEMM_PTR_SCRATCH, (cid, CUDAExt._gemm_stream_id(s_m)))
        @test_throws ErrorException _gg_capture(s_m) do
            CUDAExt._execute_gemm_plan!(plan_m, dmC, dmA, dmB, αm, βm, true, false)
        end
        @test !haskey(CUDAExt._TK_GEMM_PTR_SCRATCH, (cid, CUDAExt._gemm_stream_id(s_m)))
        CUDA.stream!(() -> CUDAExt._execute_gemm_plan!(plan_m, dmC, dmA, dmB, αm, βm, true, false), s_m)
        CUDA.synchronize(s_m)
        @test haskey(CUDAExt._TK_GEMM_PTR_SCRATCH, (cid, CUDAExt._gemm_stream_id(s_m)))
        g_m = _gg_capture(s_m) do
            CUDAExt._execute_gemm_plan!(plan_m, dmC, dmA, dmB, αm, βm, true, false)
        end
        @test !isnothing(g_m)
        copyto!(dmC, hmC)
        exec_m = CUDA.instantiate(g_m)
        CUDA.launch(exec_m, CUDA.stream())
        CUDA.synchronize()
        ref_m, mask_m = _ref_exec(hmC, hmA, hmB, descs_m, αm, βm, true, false)
        out_m = Array(dmC)
        @test norm(out_m[mask_m] - ref_m[mask_m]) <= 1.0e-4 * max(norm(ref_m[mask_m]), 1.0)
        @test isequal(out_m[.!mask_m], hmC[.!mask_m])
        finalize(exec_m)
        finalize(g_m)
        TensorKit._unpin_gpu_gemm_stream!(s_m)
        CUDAExt._free_gemm_plan!(plan_m)
    end

    @timedtestset "empty_globalcaches! preserves pinned graph plans & frees unpinned" begin
        TensorKit._reclaim_gpu_gemm_caches!(; include_pinned = true)
        @test isempty(CUDAExt._TK_GEMM_CACHE)

        # 3 equal large sectors (batched) + 1 larger sector (single) + 1 small sector
        Vp = U1Space(-2 => 72, -1 => 72, 0 => 72, 1 => 96, 2 => 16)
        Vu = U1Space(0 => 20, 1 => 12)
        hAp, hBp, hCp = _gg_rand_tm(rng, ComplexF32, Vp ← Vp), _gg_rand_tm(rng, ComplexF32, Vp ← Vp), _gg_rand_tm(rng, ComplexF32, Vp ← Vp)
        dAp, dBp, dCp = _gg_to_gpu(hAp), _gg_to_gpu(hBp), _gg_to_gpu(hCp)
        dAu, dBu, dCu = _gg_to_gpu(_gg_rand_tm(rng, ComplexF32, Vu ← Vu)), _gg_to_gpu(_gg_rand_tm(rng, ComplexF32, Vu ← Vu)), _gg_to_gpu(_gg_rand_tm(rng, ComplexF32, Vu ← Vu))

        # Cold plan capture miss on unwarmed `Vp` throws without poisoning cache
        cap_s = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        @test_throws ErrorException _gg_capture(cap_s) do
            mul!(dCp, dAp, dBp, ComplexF32(1), ComplexF32(0))
        end
        @test isempty(CUDAExt._TK_GEMM_CACHE)

        # Warm `Vp` on `cap_s` and `Vu` on default stream
        CUDA.stream!(() -> mul!(dCp, dAp, dBp, ComplexF32(1), ComplexF32(0)), cap_s)
        CUDA.synchronize(cap_s)
        mul!(dCu, dAu, dBu, ComplexF32(1), ComplexF32(0))
        CUDA.synchronize()
        @test length(CUDAExt._TK_GEMM_CACHE) == 2
        @test TensorKit.gemm_cache_bytes() > 0
        @test TensorKit.cache_bytes(; device_only = true, gemm = true) ==
            TensorKit.cache_bytes(; device_only = true, gemm = false) + TensorKit.gemm_cache_bytes()

        # Capture `Vp` with pre-seeded `-1` and signed `-0.0` (no prior warmup of `-1` needed)
        g = _gg_capture(cap_s) do
            mul!(dCp, dAp, dBp, ComplexF32(-1), ComplexF32(-0.0f0))
        end
        @test !isnothing(g)

        # `empty_globalcaches!()` must free `Vu` (unpinned) while preserving pinned `Vp`
        TensorKit.empty_globalcaches!()
        @test length(CUDAExt._TK_GEMM_CACHE) == 1
        @test any(CUDAExt._is_entry_pinned, values(CUDAExt._TK_GEMM_CACHE))

        # Replay after `empty_globalcaches!()` still matches reference
        fill!(dCp.data, ComplexF32(NaN))
        exec = CUDA.instantiate(g)
        CUDA.launch(exec, CUDA.stream())
        CUDA.synchronize()
        ref = mul!(_gg_wide_tm(hCp), _gg_wide_tm(hAp), _gg_wide_tm(hBp), ComplexF64(-1), ComplexF64(0))
        out = _gg_to_host(dCp)
        @test all(isfinite, out.data)
        @test norm(out - ref) <= 2.0e-4 * max(norm(ref), 1.0)

        # Unpin stream, then `empty_globalcaches!()` frees `Vp` too
        finalize(exec)
        finalize(g)
        TensorKit._unpin_gpu_gemm_stream!(cap_s)
        TensorKit.empty_globalcaches!()
        @test isempty(CUDAExt._TK_GEMM_CACHE)
        @test isempty(CUDAExt._TK_GEMM_PTR_SCRATCH)

        # `Trivial`-sector cache hit (no growth on repeat) + CUDA graph capture & replay
        hAt = _gg_rand_tm(rng, ComplexF32, ℂ^80 ← ℂ^96)
        hBt = _gg_rand_tm(rng, ComplexF32, ℂ^96 ← ℂ^72)
        hCt = _gg_rand_tm(rng, ComplexF32, ℂ^80 ← ℂ^72)
        dAt, dBt, dCt = _gg_to_gpu(hAt), _gg_to_gpu(hBt), _gg_to_gpu(hCt)
        s_t = CUDA.CuStream(; flags = CUDA.STREAM_NON_BLOCKING)
        CUDA.stream!(() -> mul!(dCt, dAt, dBt, ComplexF32(1), ComplexF32(0)), s_t)
        CUDA.stream!(() -> mul!(dCt, dAt, dBt, ComplexF32(1), ComplexF32(0)), s_t)
        CUDA.synchronize(s_t)
        @test length(CUDAExt._TK_GEMM_CACHE) == 1
        g_t = _gg_capture(s_t) do
            mul!(dCt, dAt, dBt, ComplexF32(-1), ComplexF32(0))
        end
        @test !isnothing(g_t)
        @test length(CUDAExt._TK_GEMM_CACHE) == 1
        TensorKit.empty_globalcaches!()
        @test length(CUDAExt._TK_GEMM_CACHE) == 1
        fill!(dCt.data, ComplexF32(NaN))
        exec_t = CUDA.instantiate(g_t)
        CUDA.launch(exec_t, CUDA.stream())
        CUDA.synchronize()
        ref_t = mul!(_gg_wide_tm(hCt), _gg_wide_tm(hAt), _gg_wide_tm(hBt), ComplexF64(-1), ComplexF64(0))
        out_t = _gg_to_host(dCt)
        @test all(isfinite, out_t.data)
        @test norm(out_t - ref_t) <= 2.0e-4 * max(norm(ref_t), 1.0)
        finalize(exec_t)
        finalize(g_t)
        TensorKit._unpin_gpu_gemm_stream!(s_t)
        TensorKit.empty_globalcaches!()
        @test isempty(CUDAExt._TK_GEMM_CACHE)

        # In-flight lease protects plan from eviction/reclaim and defers forced reclaim cleanly
        pl = CUDAExt._get_dense_mul_plan(
            TensorKit.blockstructure(ℂ^16 ← ℂ^16),
            TensorKit.blockstructure(ℂ^16 ← ℂ^16),
            TensorKit.blockstructure(ℂ^16 ← ℂ^16),
            false, false, Float32, ctx; lease = true,
        )
        @test CUDAExt._in_flight_count(pl) == 1
        TensorKit.empty_globalcaches!()
        @test length(CUDAExt._TK_GEMM_CACHE) == 1
        TensorKit._reclaim_gpu_gemm_caches!(; include_pinned = true)
        @test isempty(CUDAExt._TK_GEMM_CACHE)
        @test any(v -> v === pl, CUDAExt._DEFERRED_GEMM_VICTIMS)
        CUDAExt._release_gemm_plan!(pl)
        @test CUDAExt._in_flight_count(pl) == 0
        TensorKit.empty_globalcaches!()
        @test isempty(CUDAExt._DEFERRED_GEMM_VICTIMS)

        # Dead/GC'd owner stream must escalate to multi_stream / full context sync
        # rather than treating the stream as already finished (Goldfish #4).
        pl_dead = CUDAExt._get_dense_mul_plan(
            TensorKit.blockstructure(ℂ^8 ← ℂ^8),
            TensorKit.blockstructure(ℂ^8 ← ℂ^8),
            TensorKit.blockstructure(ℂ^8 ← ℂ^8),
            false, false, Float32, ctx,
        )
        pl_dead.multi_stream = false
        pl_dead.owner_stream = WeakRef(nothing)
        CUDAExt._record_plan_stream_locked!(pl_dead, CUDA.stream())
        @test pl_dead.multi_stream
        @test pl_dead.owner_stream === nothing
        # Eviction with a dead owner stream must still safely sync ctx and free the plan.
        pl_dead.multi_stream = false
        pl_dead.owner_stream = WeakRef(nothing)
        CUDAExt._sync_and_free_gemm_victims!(; plans = [pl_dead])
        @test pl_dead.small_descs === nothing || CUDAExt._cu_is_freed(pl_dead.small_descs) ||
            pl_dead.large_descs === nothing || CUDAExt._cu_is_freed(pl_dead.large_descs) ||
            pl_dead.zero_descs === nothing || CUDAExt._cu_is_freed(pl_dead.zero_descs) ||
            !isempty(pl_dead.singles)

        # Dead/GC'd pointer-scratch owner stream also falls back cleanly to context sync.
        ps_dead = CUDAExt._get_ptr_scratch(ctx, 16)
        ps_dead.owner_stream = WeakRef(nothing)
        CUDAExt._sync_and_free_gemm_victims!(; ptrs = [ps_dead])
        @test CUDAExt._cu_is_freed(ps_dead.ptrA)

        # Per-thread (ctx, stream) cache avoids task_local_storage allocation on short-lived tasks (#17).
        # Capture `st` on the parent task because CUDA.jl uses per-task default streams.
        st_parent = CUDA.stream()
        @test CUDAExt._gemm_ctx_id(ctx) != UInt(0)
        @test CUDAExt._gemm_stream_id(st_parent) != UInt64(0)
        t_res = fetch(@async (CUDAExt._gemm_ctx_id(ctx), CUDAExt._gemm_stream_id(st_parent)))
        @test t_res[1] == CUDAExt._gemm_ctx_id(ctx)
        @test t_res[2] == CUDAExt._gemm_stream_id(st_parent)
    end

    TensorKit._reclaim_gpu_gemm_caches!(; include_pinned = true)
end
