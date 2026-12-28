using CUDA, CUDA.cuRAND
using KrylovKit
using Test, TestExtras
using TensorKit
using TensorKit: MemoizationKit, twist, sectorstructure, treebraider

const GPUExt = Base.get_extension(TensorKit, :TensorKitGPUArraysExt)
const DEVICE_CACHE_FNS = (
    TensorKit.device_treebraider,
    TensorKit.device_treetransposer,
    TensorKit.device_treetracer,
    TensorKit.device_treetwister,
)

function _restore_device_caches!()
    default_bytes = TensorKit.DEVICE_TREE_CACHE_MAX_BYTES[]
    for f in DEVICE_CACHE_FNS
        MemoizationKit.set_cache_size!(f, default_bytes; by = MemoizationKit.cachesize)
    end
    TensorKit.empty_caches!(; device_only = true)
    return nothing
end

@timedtestset "CUDA device tree-transformer cache bounds and reclaim" begin
    @test GPUExt !== nothing
    TensorKit.empty_globalcaches!()

    try
        @test TensorKit.cache_bytes(; device_only = true) == 0
        @test TensorKit.empty_caches!(; device_only = true) === nothing
        @test_throws ArgumentError TensorKit.empty_caches!(; weights_only = true, device_only = true)
        @test_throws ArgumentError TensorKit.cache_bytes(; weights_only = true, device_only = true)

        # Default settings: byte-measured with 512 MiB cap per cache
        @test TensorKit.DEVICE_TREE_CACHE_MAX_BYTES[] == 512 * 1024 * 1024
        for f in DEVICE_CACHE_FNS
            @test MemoizationKit.default_cache_settings(f) ===
                (; measure = "bytes", maxsize = 512 * 1024 * 1024)
        end

        # Populate all four device tree-transformer caches (unique, generic, trace, twist)
        V_u1 = U1Space(-1 => 2, 0 => 3, 1 => 2)
        W_u1 = V_u1 ⊗ V_u1 ← V_u1 ⊗ V_u1
        V_su2 = SU2Space(0 => 2, 1 // 2 => 2, 1 => 1)
        W_su2 = V_su2 ⊗ V_su2 ← V_su2 ⊗ V_su2
        p = ((2, 1), (4, 3))
        p_planar = ((4, 3), (2, 1))
        W_u1_t = permute(W_u1, p_planar)

        tr_unique = TensorKit.device_treetransposer(CuVector{Float64}, W_u1_t, W_u1, p_planar, false)
        @test tr_unique isa GPUExt.DeviceUniqueTreeTransformer
        sz_unique = @constinferred MemoizationKit.cachesize(tr_unique)
        @test sz_unique == sizeof(tr_unique) + sizeof(tr_unique.blocks) + sizeof(tr_unique.work_offsets)
        @test sz_unique > sizeof(tr_unique)

        tr_generic = TensorKit.device_treebraider(
            CuVector{Float64}, W_su2, W_su2, p, false, (1, 2, 3, 4), (false, false, false, false)
        )
        @test tr_generic isa GPUExt.DeviceGenericTreeTransformer
        sz_generic = @constinferred MemoizationKit.cachesize(tr_generic)
        @test sz_generic == sizeof(tr_generic) +
            sizeof(tr_generic.unique_blocks.blocks) + sizeof(tr_generic.unique_blocks.work_offsets) +
            sizeof(tr_generic.blocks) + sizeof(tr_generic.work_offsets) +
            sizeof(tr_generic.coeffs) + sizeof(tr_generic.structs_dst) + sizeof(tr_generic.structs_src)
        @test sz_generic > sizeof(tr_generic)

        W_tr_src = V_su2 ⊗ V_su2 ⊗ V_su2 ← V_su2 ⊗ V_su2 ⊗ V_su2
        W_tr_dst = V_su2 ⊗ V_su2 ← V_su2 ⊗ V_su2
        tr_trace = TensorKit.device_treetracer(
            CuVector{Float64}, W_tr_dst, W_tr_src, ((1, 2), (4, 5)), ((3,), (6,))
        )
        @test tr_trace isa GPUExt.DeviceTraceTransformer
        sz_trace = @constinferred MemoizationKit.cachesize(tr_trace)
        @test sz_trace == sizeof(tr_trace) +
            sizeof(tr_trace.blocks) + sizeof(tr_trace.work_offsets) +
            sizeof(tr_trace.coeffs) + sizeof(tr_trace.structs_dst) +
            sizeof(tr_trace.sources) + sizeof(tr_trace.partial_offsets)
        @test sz_trace > sizeof(tr_trace)

        tr_twist = TensorKit.device_treetwister(
            CuVector{Float64}, W_u1, W_u1, ((1, 2), (3, 4)), false, (true, false, false, false), false
        )
        @test tr_twist isa GPUExt.DeviceUniqueTreeTransformer
        @test (@constinferred MemoizationKit.cachesize(tr_twist)) > sizeof(tr_twist)

        # Empty device transformer still has strictly positive cachesize
        empty_tr = GPUExt.DeviceUniqueTreeTransformer(
            GPUExt.UniqueTransformerBlock{Float64, 2}[], Int[], 0
        )
        @test MemoizationKit.cachesize(empty_tr) > 0

        # All four caches are byte-measured by default and sum to cache_bytes(; device_only = true)
        expected_total = 0
        for f in DEVICE_CACHE_FNS
            cache = only(MemoizationKit.cache_info(f)).second
            stats = MemoizationKit.cache_stats(cache)
            @test stats.by === MemoizationKit.cachesize
            @test stats.maxsize == 512 * 1024 * 1024
            @test stats.currentsize > 0
            expected_total += stats.currentsize
        end
        @test TensorKit.cache_bytes(; device_only = true) == expected_total
        @test TensorKit.cache_bytes() >= expected_total

        # Selective clearing: device_only leaves host caches and KrylovKit weights cache intact
        t_host = randn(Float64, W_su2)
        _ = KrylovKit.innerweights(t_host)
        wb = TensorKit.cache_bytes(; weights_only = true)
        @test wb > 0
        ss_cache = only(MemoizationKit.cache_info(sectorstructure)).second
        tb_cache = only(MemoizationKit.cache_info(treebraider)).second
        @test !isempty(ss_cache)
        @test !isempty(tb_cache)

        TensorKit.empty_caches!(; weights_only = true)
        @test TensorKit.cache_bytes(; weights_only = true) == 0
        @test TensorKit.cache_bytes(; device_only = true) == expected_total

        _ = KrylovKit.innerweights(t_host)
        TensorKit.empty_caches!(; device_only = true)
        @test TensorKit.cache_bytes(; device_only = true) == 0
        @test TensorKit.cache_bytes(; weights_only = true) == wb
        @test !isempty(ss_cache)
        @test !isempty(tb_cache)
        for f in DEVICE_CACHE_FNS
            @test all(isempty(c) for (_, c) in MemoizationKit.cache_info(f))
        end

        # Clearing and recomputing gives identical GPU results
        t_gpu = cuRAND.randn(Float64, W_su2)
        ref_braid = Array(braid(t_gpu, p, (1, 2, 3, 4)).data)
        ref_trans = Array(transpose(t_gpu, p_planar).data)
        @test TensorKit.cache_bytes(; device_only = true) > 0

        TensorKit.empty_caches!(; device_only = true)
        @test TensorKit.cache_bytes(; device_only = true) == 0

        @test Array(braid(t_gpu, p, (1, 2, 3, 4)).data) == ref_braid
        @test Array(transpose(t_gpu, p_planar).data) == ref_trans

        # Byte cap enforcement: cache stays at or below maxsize across distinct spaces
        cap = sz_generic
        MemoizationKit.set_cache_size!(TensorKit.device_treebraider, cap; by = MemoizationKit.cachesize)
        braid_cache = only(MemoizationKit.cache_info(TensorKit.device_treebraider)).second
        for d in 1:6
            Vd = SU2Space(0 => d, 1 // 2 => d + 1, 1 => 1)
            Wd = Vd ⊗ Vd ← Vd ⊗ Vd
            TensorKit.device_treebraider(
                CuVector{Float64}, Wd, Wd, p, false, (1, 2, 3, 4), (false, false, false, false)
            )
            stats = MemoizationKit.cache_stats(braid_cache)
            @test stats.by === MemoizationKit.cachesize
            @test stats.currentsize <= cap
            @test stats.length <= 1
            @test stats.currentsize == sum(MemoizationKit.cachesize, values(braid_cache); init = 0)
        end

        # Zero byte cap keeps the cache empty while still returning valid results
        MemoizationKit.set_cache_size!(TensorKit.device_treebraider, 0; by = MemoizationKit.cachesize)
        @test isempty(braid_cache)
        @test Array(braid(t_gpu, p, (1, 2, 3, 4)).data) == ref_braid
        @test isempty(braid_cache)

        # `set_device_cache_bytes!` updates both default and already-instantiated caches
        TensorKit.set_device_cache_bytes!(512 * 1024 * 1024)
        braid(t_gpu, p, (1, 2, 3, 4))
        @test !isempty(braid_cache)
        TensorKit.set_device_cache_bytes!(0)
        @test TensorKit.DEVICE_TREE_CACHE_MAX_BYTES[] == 0
        @test isempty(braid_cache)
        @test TensorKit.cache_bytes(; device_only = true) == 0

        # `cache_bytes()` includes grouped-GEMM device buffers by default (opt out via `gemm = false`)
        TensorKit._reclaim_gpu_gemm_caches!(; include_pinned = true)
        @test TensorKit.cache_bytes(; device_only = true, gemm = true) == 0
        Vm = U1Space(0 => 8, 1 => 6)
        dA = cuRAND.randn(Float32, Vm ← Vm)
        dB = cuRAND.randn(Float32, Vm ← Vm)
        dC = cuRAND.randn(Float32, Vm ← Vm)
        mul!(dC, dA, dB)
        gb = TensorKit.cache_bytes(; device_only = true, gemm = true)
        @test gb > 0
        @test TensorKit.cache_bytes() == TensorKit.cache_bytes(; gemm = false) + gb
        TensorKit._reclaim_gpu_gemm_caches!(; include_pinned = true)
        @test TensorKit.cache_bytes(; device_only = true, gemm = true) == 0
    finally
        TensorKit.set_device_cache_bytes!(TensorKit.DEFAULT_DEVICE_TREE_CACHE_BYTES)
        _restore_device_caches!()
    end
end
