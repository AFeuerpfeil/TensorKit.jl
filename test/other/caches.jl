using Test, TestExtras
using TensorKit
using TensorKit: MemoizationKit, sectorstructure, degeneracystructure

@testset "Cache structure keys" begin
    V1 = SU2Space(0 => 2, 1 // 2 => 3)
    V2 = SU2Space(0 => 4, 1 // 2 => 1)
    W1, W2 = V1 ⊗ V1 ← V1, V2 ⊗ V2 ← V2
    empty_globalcaches!()
    s1 = @constinferred sectorstructure(W1)
    @test s1 === @constinferred sectorstructure(W2)
    fresh = MemoizationKit.uncached(sectorstructure, W1)
    @test s1.blocksectors == fresh.blocksectors
    @test s1.fusiontrees == fresh.fusiontrees
    @test parent(only(MemoizationKit.cachekey(sectorstructure, W1))) === W1
    @test length(only(MemoizationKit.cache_info(sectorstructure)).second) == 1
    @test (@constinferred degeneracystructure(W1)).totaldim !=
        (@constinferred degeneracystructure(W2)).totaldim
    @test length(only(MemoizationKit.cache_info(degeneracystructure)).second) == 2
end

@testset "TensorKit cached-value sizes" begin
    for I in (Z2Irrep, SU2Irrep, A4Irrep, FibonacciAnyon)
        labels = collect(Iterators.take(values(I), 2))
        V = GradedSpace{I}(labels[1] => 2, labels[2] => 2)
        W = V ⊗ V ← V ⊗ V
        p, levels = ((2, 1), (4, 3)), (1, 2, 3, 4)
        twistmask = (false, false, false, false)
        transformer = TensorKit.treebraider(Vector{Float64}, W, W, p, false, levels, twistmask)
        for value in (sectorstructure(W), degeneracystructure(W), transformer)
            bytes = @constinferred MemoizationKit.cachesize(value)
            @test 0 < bytes <= Base.summarysize(value)
        end
        for src in TensorKit.fusionblocks(W)
            result = TensorKit.fusiontreebraid(sectorscalartype(I), src, p, ((1, 2), (3, 4)))
            @test 0 < (@constinferred MemoizationKit.cachesize(result)) <= Base.summarysize(result)
        end

        # Two distinct transformer entries share structure buffers. Each entry must
        # retain its own size budget even if the degeneracy cache has been cleared.
        MemoizationKit.set_cache_size!(TensorKit.treebraider, MemoizationKit.cachesize(transformer); by = MemoizationKit.cachesize)
        try
            TensorKit.treebraider(Vector{Float64}, W, W, p, false, levels, twistmask)
            TensorKit.treebraider(Vector{Float64}, W, W, ((1, 2), (3, 4)), false, levels, twistmask)
            MemoizationKit.empty_caches!(degeneracystructure)
            cache = only(MemoizationKit.cache_info(TensorKit.treebraider)).second
            stats = MemoizationKit.cache_stats(cache)
            @test stats.by === MemoizationKit.cachesize
            @test stats.currentsize <= stats.maxsize
            @test stats.length <= 1
            @test stats.currentsize == sum(MemoizationKit.cachesize, values(cache); init = 0)

            MemoizationKit.set_cache_size!(TensorKit.treebraider, 0; by = MemoizationKit.cachesize)
            @test isempty(cache)
            @test TensorKit.treebraider(Vector{Float64}, W, W, p, false, levels, twistmask).data == transformer.data
            @test isempty(cache)
        finally
            MemoizationKit.set_cache_size!(TensorKit.treebraider, 10_000)
        end
    end

    # An empty transformer still costs space, and arbitrary-precision coefficients
    # include their referenced storage instead of just the array's pointer slots.
    strides = TensorKit.StridedStructure{2}[]
    empty_transformer = TensorKit.UniqueTreeTransformer(Tuple{Float64, Int, Int}[], strides, strides)
    @test MemoizationKit.cachesize(empty_transformer) > 0
    big_transformer = TensorKit.UniqueTreeTransformer([(BigFloat(1), 1, 1)], strides, strides)
    @test MemoizationKit.cachesize(big_transformer) >= Base.summarysize(big_transformer.data)
end

# A cache owned by another module must survive TensorKit's cache clearing.
MemoizationKit.@cached unrelated_cache(x) = [x]

@testset "TensorKit cache management" begin
    retained = unrelated_cache(1)
    try
        V = SU2Space(0 => 2, 1 // 2 => 2)
        t = rand(V ⊗ V ← V ⊗ V)
        @test (@constinferred transpose(transpose(t))) ≈ t
        p = ((2, 1), (4, 3))
        @test (@constinferred permute(permute(t, p), p)) ≈ t
        info = sprint(TensorKit.global_cache_info)
        @test occursin("treebraider", info)
        @test empty_globalcaches!() === nothing
        @test all(isempty(cache) for (_, cache) in MemoizationKit.cache_info(TensorKit))
        @test TensorKit.cache_bytes() == 0
        @test TensorKit.cache_bytes(; weights_only = true) == 0
        @test TensorKit.cache_bytes(; device_only = true) == 0
        @test TensorKit.empty_caches!() === nothing
        @test TensorKit.empty_caches!(; weights_only = true) === nothing
        @test TensorKit.empty_caches!(; device_only = true) === nothing
        @test_throws ArgumentError TensorKit.empty_caches!(; weights_only = true, device_only = true)
        @test_throws ArgumentError TensorKit.cache_bytes(; weights_only = true, device_only = true)
        @test TensorKit.DEVICE_TREE_CACHE_MAX_BYTES[] == 512 * 1024 * 1024
        for f in (
                TensorKit.device_treebraider, TensorKit.device_treetransposer,
                TensorKit.device_treetracer, TensorKit.device_treetwister,
            )
            @test MemoizationKit.default_cache_settings(f) ===
                (; measure = "bytes", maxsize = TensorKit.DEVICE_TREE_CACHE_MAX_BYTES[])
        end
        # `set_device_cache_bytes!` updates default & rejects negative values
        orig_dev_bytes = TensorKit.DEVICE_TREE_CACHE_MAX_BYTES[]
        try
            @test_throws ArgumentError TensorKit.set_device_cache_bytes!(-1)
            @test TensorKit.set_device_cache_bytes!(128 * 1024 * 1024) == 128 * 1024 * 1024
            @test TensorKit.DEVICE_TREE_CACHE_MAX_BYTES[] == 128 * 1024 * 1024
            @test MemoizationKit.default_cache_settings(TensorKit.device_treebraider) ===
                (; measure = "bytes", maxsize = 128 * 1024 * 1024)
            @static if VERSION >= v"1.11.0-DEV.469"
                @test Base.ispublic(TensorKit, :set_device_cache_bytes!)
            end
            # `gemm` keyword on `cache_bytes` is accepted on CPU (returns 0 without CUDA)
            @test TensorKit.cache_bytes(; gemm = true) == TensorKit.cache_bytes(; gemm = false)
            @test TensorKit.cache_bytes(; device_only = true, gemm = true) ==
                TensorKit.cache_bytes(; device_only = true, gemm = false)

            # CUDA adapter CPU fallbacks & blockview protocol
            @test TensorKit.cuda_ctx() === nothing
            @test TensorKit.cuda_ctx_id() === UInt(0)
            @test TensorKit.gemm_ctx_id(:not_a_ctx) === UInt(0)
            @test !TensorKit.cuda_ctx_isvalid(:not_a_ctx)
            @test TensorKit.gemm_stream_id(:not_a_stream) === UInt64(0)
            @test TensorKit.cuda_stream_id() === UInt(0)
            @test !TensorKit.is_gemm_capturing()
            @test !TensorKit.is_gemm_capturing(:not_a_stream)
            @test TensorKit.gemm_device_id(Float32[1, 2]) === -1
            @test TensorKit.with_gemm_dev(() -> 99, :cpu) == 99
            @test TensorKit.with_valid_ctx(() -> 99, :not_a_ctx) === nothing
            @test TensorKit.collect_valid_ctxs!(Any[], Any[]) === nothing
            @test !TensorKit.sync_context!(:not_a_ctx)
            @test TensorKit.drain_retired_streams!() === nothing
            @test TensorKit.is_stream_live(nothing)
            @test !TensorKit.is_stream_live(:not_a_stream)
            @test TensorKit.is_stream_entry_live_other(UInt64(1), nothing, UInt64(2))
            @test !TensorKit.is_stream_entry_live_other(UInt64(1), nothing, UInt64(1))
            @test TensorKit.alloc_on_helper_stream(() -> 123) == 123
            @test TensorKit.gemm_scalar(Float32, 2.0) === 2.0f0
            @test TensorKit.ensure_gemm_scalars_seeded!(:cpu, Float32) === nothing
            @test TensorKit.gemm_scalar_ref(:cpu, Float32, 1.5) isa Base.RefValue{Float32}
            @test TensorKit.raw_cu_ptr(Float32[1]) isa Vector{Float32}
            @test !TensorKit.cu_buffers_overlap(Float32[1], Float32[2])
            @test TensorKit.safe_unsafe_free!(Float32[1]) === nothing
            @test TensorKit.upload_uncached(Vector, 1:3) == [1, 2, 3]
            @test TensorKit.raw_device_vec([1, 2]) == [1, 2]
            @test TensorKit.lookup_gemm_plan(:k, :st) === nothing
            @test TensorKit.reclaim_gpu_gemm_caches!() === nothing
            @test TensorKit.gemm_cache_bytes() == 0
            @test TensorKit.unpin_gpu_gemm_stream!(:st) === nothing
            @test_throws ErrorException TensorKit.get_ptr_scratch(:cpu, 4)
            @test_throws ErrorException TensorKit.build_gemm_plan(TensorKit.GemmBlockDesc[], :cpu)

            @test !TensorKit.blockview_releasable(t)
            @test !TensorKit.blockview_releasable(adjoint(t))
            @test TensorKit.release_blockview!(zeros(2, 2)) === nothing
            c0 = first(blocksectors(t))
            @test TensorKit.blockview(t, c0) == block(t, c0)
            cnt = 0
            TensorKit.foreachblockview(t, adjoint(t)) do _, (b1, b2)
                cnt += 1
                @test size(b1) == size(b2)
            end
            @test cnt == length(blocksectors(t))
            @test TensorKit.with_blockviews(c0, t) do _, (b,)
                size(b)
            end == size(block(t, c0))
        finally
            TensorKit.set_device_cache_bytes!(orig_dev_bytes)
        end
        @test unrelated_cache(1) === retained
    finally
        MemoizationKit.empty_caches!(unrelated_cache)
    end
end
