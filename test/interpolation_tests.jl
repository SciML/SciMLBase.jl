using SciMLBase
using Test
using Random: Xoshiro, shuffle

# Synthetic saved data for a two-state trajectory.
t = [0.0, 1.0, 2.0, 3.0]
u = [[1.0, 2.0], [1.5, 2.4], [2.1, 2.9], [2.8, 3.5]]
du = [[0.4, 0.3], [0.5, 0.4], [0.6, 0.5], [0.7, 0.6]]

hermite = SciMLBase.HermiteInterpolation(t, u, du)
linear = SciMLBase.LinearInterpolation(t, u)

# Non-dense `du` must share the container type of the dense case so that the
# concrete type is invariant across dense/non-dense.
empty_du = similar(du, 0)
basic_dense = SciMLBase.BasicInterpolation(t, u, du, true)
basic_nondense = SciMLBase.BasicInterpolation(t, u, empty_du, false)

# points to probe: interior nodes and interval midpoints (non-node values force
# the interpolant math rather than exact node lookup)
scalar_tvals = [0.0, 0.5, 1.0, 1.5, 2.5, 3.0]
vector_tvals = [0.5, 1.5, 2.5]

oop(interp, tvals, idxs, deriv, cont) = interp(tvals, idxs, deriv, nothing, cont)

getu(x) = x isa SciMLBase.AbstractDiffEqArray ? x.u : x

@testset "Type invariance across dense/non-dense" begin
    @test typeof(basic_dense) == typeof(basic_nondense)
    # sanity: the switched type differs from the delegates it wraps
    @test basic_dense isa SciMLBase.BasicInterpolation
    @test basic_nondense isa SciMLBase.BasicInterpolation
end

@testset "interp_summary" begin
    @test SciMLBase.interp_summary(basic_dense) == "3rd order Hermite"
    @test SciMLBase.interp_summary(basic_nondense) == "1st order linear"
    @test SciMLBase.interp_summary(basic_dense) ==
        SciMLBase.interp_summary(hermite)
    @test SciMLBase.interp_summary(basic_nondense) ==
        SciMLBase.interp_summary(linear)
end

@testset "Out-of-place correctness vs delegates" begin
    for cont in (:left, :right)
        for deriv in (Val{0}, Val{1})
            for idxs in (nothing, 1, 2, [1], [1, 2])
                # dense == Hermite
                for tv in scalar_tvals
                    @test getu(oop(basic_dense, tv, idxs, deriv, cont)) ==
                        getu(oop(hermite, tv, idxs, deriv, cont))
                end
                @test getu(oop(basic_dense, vector_tvals, idxs, deriv, cont)) ==
                    getu(oop(hermite, vector_tvals, idxs, deriv, cont))
                # non-dense == Linear
                for tv in scalar_tvals
                    @test getu(oop(basic_nondense, tv, idxs, deriv, cont)) ==
                        getu(oop(linear, tv, idxs, deriv, cont))
                end
                @test getu(oop(basic_nondense, vector_tvals, idxs, deriv, cont)) ==
                    getu(oop(linear, vector_tvals, idxs, deriv, cont))
            end
        end
    end
end

@testset "In-place scalar correctness vs delegates" begin
    for cont in (:left, :right)
        for deriv in (Val{0}, Val{1})
            for tv in scalar_tvals
                ob = zeros(2)
                oh = zeros(2)
                basic_dense(ob, tv, nothing, deriv, nothing, cont)
                hermite(oh, tv, nothing, deriv, nothing, cont)
                @test ob == oh

                ob2 = zeros(2)
                ol = zeros(2)
                basic_nondense(ob2, tv, nothing, deriv, nothing, cont)
                linear(ol, tv, nothing, deriv, nothing, cont)
                @test ob2 == ol
            end
        end
    end
end

@testset "In-place vector correctness vs delegates" begin
    for cont in (:left, :right)
        for deriv in (Val{0}, Val{1})
            ob = [zeros(2) for _ in vector_tvals]
            oh = [zeros(2) for _ in vector_tvals]
            basic_dense(ob, vector_tvals, nothing, deriv, nothing, cont)
            hermite(oh, vector_tvals, nothing, deriv, nothing, cont)
            @test ob == oh

            ob2 = [zeros(2) for _ in vector_tvals]
            ol = [zeros(2) for _ in vector_tvals]
            basic_nondense(ob2, vector_tvals, nothing, deriv, nothing, cont)
            linear(ol, vector_tvals, nothing, deriv, nothing, cont)
            @test ob2 == ol
        end
    end
end

@testset "strip_interpolation" begin
    @test SciMLBase.strip_interpolation(basic_dense) === basic_dense
    @test SciMLBase.strip_interpolation(basic_nondense) === basic_nondense
end

@testset "Inference and allocations" begin
    for interp in (basic_dense, basic_nondense)
        for deriv in (Val{0}, Val{1})
            @inferred interp(1.5, nothing, deriv, nothing, :left)
            @inferred interp(1.5, 1, deriv, nothing, :left)
            @inferred interp(1.5, [1, 2], deriv, nothing, :left)
            out = zeros(2)
            @inferred interp(out, 1.5, nothing, deriv, nothing, :left)
        end
    end

    # The scalar in-place path must be allocation-free post-warmup for the
    # switched type in both modes AND the legacy types: no per-call wrapper
    # construction, no dynamic dispatch from the Type-argument
    # non-specialization heuristic on `deriv` (hence `deriv::D where {D}` in
    # this harness too — an unannotated Type slot would re-box in the harness
    # itself and be misattributed to the library), and no boxed ordering from
    # a runtime-`rev` sorted search.
    function scalar_inplace_allocs(itp, out, deriv::D) where {D}
        itp(out, 1.5, nothing, deriv, nothing, :left)
        itp(out, 1.5, nothing, deriv, nothing, :left)
        return @allocated itp(out, 1.5, nothing, deriv, nothing, :left)
    end
    out = zeros(2)
    for deriv in (Val{0}, Val{1})
        @test scalar_inplace_allocs(basic_dense, out, deriv) == 0
        @test scalar_inplace_allocs(basic_nondense, out, deriv) == 0
        @test scalar_inplace_allocs(hermite, out, deriv) == 0
        @test scalar_inplace_allocs(linear, out, deriv) == 0
    end

    # Vector-tvals calls return a DiffEqArray whose two SymbolCache metadata
    # type parameters are not inferred for ANY interpolation type (a
    # pre-existing property of the DiffEqArray constructor; verified identical
    # for HermiteInterpolation/LinearInterpolation on master). The data
    # parameters ARE fully inferred. So for the vector path, pin inference
    # PARITY: the runtime dense branch must add zero inference degradation
    # over the legacy type it corresponds to.
    argtypes(idxs) = (Vector{Float64}, idxs, Type{Val{0}}, Nothing, Symbol)
    for idxs_T in (Nothing, Int)
        rt_basic_dense = Base.return_types(basic_dense, argtypes(idxs_T))
        rt_basic_nondense = Base.return_types(basic_nondense, argtypes(idxs_T))
        rt_hermite = Base.return_types(hermite, argtypes(idxs_T))
        rt_linear = Base.return_types(linear, argtypes(idxs_T))
        @test only(rt_basic_dense) == only(rt_hermite)
        @test only(rt_basic_nondense) == only(rt_linear)
        # and the inferred type is a DiffEqArray, not Any or a Union
        @test only(rt_basic_dense) <: SciMLBase.AbstractDiffEqArray
        @test only(rt_basic_nondense) <: SciMLBase.AbstractDiffEqArray
    end
end

@testset "sensitivitymode toggling" begin
    sdense = SciMLBase.enable_interpolation_sensitivitymode(basic_dense)
    snondense = SciMLBase.enable_interpolation_sensitivitymode(basic_nondense)
    @test sdense isa SciMLBase.BasicInterpolation
    @test sdense.sensitivitymode
    @test sdense.dense           # dense flag preserved
    @test snondense.sensitivitymode
    @test !snondense.dense
    # type still invariant after enabling sensitivity mode
    @test typeof(sdense) == typeof(snondense)
    # the warm-start state survives the reconstruction (same ts, same guesses)
    @test sdense.guesser === basic_dense.guesser
    # exact node lookups still work under sensitivity mode
    @test getu(oop(sdense, 1.0, nothing, Val{0}, :left)) == u[2]
    # interpolating between nodes must error under sensitivity mode
    @test_throws ErrorException oop(sdense, 1.5, nothing, Val{0}, :left)
    @test_throws ErrorException oop(snondense, 1.5, nothing, Val{0}, :left)
end

# The scalar paths warm-start their interval search from the Guesser stored in
# BasicInterpolation. Pin that this is a pure speedup: scalar results equal the
# hint-free legacy types' results exactly, for correlated (ascending /
# descending) and uncorrelated (shuffled) access orders, on evenly spaced grids
# (linear-extrapolation guess) and geometrically stretched grids (previous-hit
# guess), in both time directions, for both continuities.
@testset "Guesser warm-started scalar search" begin
    npts = 401
    uniform_t = collect(range(0.0, 10.0; length = npts))
    r = 1.015 .^ (0:(npts - 2))
    geometric_t = vcat(0.0, 10.0 .* cumsum(r) ./ sum(r))
    @test SciMLBase.BasicInterpolation(
        uniform_t, [[0.0]], [[0.0]], true
    ).guesser.linear_lookup
    @test !SciMLBase.BasicInterpolation(
        geometric_t, [[0.0]], [[0.0]], true
    ).guesser.linear_lookup
    for base_t in (uniform_t, geometric_t), reverse_time in (false, true)
        tg = reverse_time ? reverse(base_t) : base_t
        ug = [[sin(x), cos(x)] for x in tg]
        dug = [[cos(x), -sin(x)] for x in tg]
        bd = SciMLBase.BasicInterpolation(tg, ug, dug, true)
        bn = SciMLBase.BasicInterpolation(tg, ug, similar(dug, 0), false)
        h = SciMLBase.HermiteInterpolation(tg, ug, dug)
        l = SciMLBase.LinearInterpolation(tg, ug)
        tq = collect(range(0.005, 9.995; length = 499))
        for tvals in (tq, reverse(tq), shuffle(Xoshiro(1), tq)),
                cont in (:left, :right)

            @test all(
                bd(tv, nothing, Val{0}, nothing, cont) ==
                    h(tv, nothing, Val{0}, nothing, cont) for tv in tvals
            )
            @test all(
                bn(tv, nothing, Val{0}, nothing, cont) ==
                    l(tv, nothing, Val{0}, nothing, cont) for tv in tvals
            )
        end
        # node values are hit exactly through the hinted path too
        @test all(
            bd(tg[k], nothing, Val{0}, nothing, :left) == ug[k]
                for k in eachindex(tg)
        )
        # the warm start engages: a scalar query records a previous hit
        if !bd.guesser.linear_lookup
            bd.guesser.idx_prev[] = 1
            bd(tg[end ÷ 2] + 1.0e-3, nothing, Val{0}, nothing, :left)
            @test bd.guesser.idx_prev[] != 1
        end
    end
end

@testset "Single and duplicated timepoints" begin
    function allpaths(itp, tv, deriv, cont)
        s = itp(tv, nothing, deriv, nothing, cont)
        v = only(itp([tv], nothing, deriv, nothing, cont).u)
        o = zeros(length(s))
        itp(o, tv, nothing, deriv, nothing, cont)
        ov = [zeros(length(s))]
        itp(ov, [tv], nothing, deriv, nothing, cont)
        @test s == v == o == only(ov)
        return s
    end
    dense_interps(ts, us, dus) = (
        SciMLBase.HermiteInterpolation(ts, us, dus),
        SciMLBase.BasicInterpolation(ts, us, dus, true),
    )

    for itp in dense_interps([0.0], [[1.0]], [[-1.0]])
        @test allpaths(itp, 0.0, Val{0}, :left) == [1.0]
        @test allpaths(itp, 0.0, Val{1}, :left) == [-1.0]
        @test allpaths(itp, 0.0, Val{1}, :right) == [-1.0]
        @test_throws ErrorException itp(0.0, nothing, Val{2}, nothing, :left)
        @test_throws ErrorException itp([0.0], nothing, Val{2}, nothing, :left)
    end
    @test_throws ErrorException SciMLBase.LinearInterpolation([0.0], [[1.0]])(
        0.0, nothing, Val{1}, nothing, :left
    )
    @test_throws ErrorException SciMLBase.BasicInterpolation(
        [0.0], [[1.0]], Vector{Float64}[], false
    )([0.0], nothing, Val{1}, nothing, :left)
    @test allpaths(SciMLBase.ConstantInterpolation([0.0], [[1.0]]), 0.0, Val{1}, :left) ==
        [0.0]

    for itp in dense_interps(
            [0.0, 0.0, 1.0], [[1.0], [2.0], [2exp(-1)]], [[-1.0], [-2.0], [-2exp(-1)]]
        )
        @test allpaths(itp, 0.0, Val{0}, :left) == [1.0]
        @test allpaths(itp, 0.0, Val{0}, :right) == [2.0]
        @test allpaths(itp, 0.0, Val{1}, :left) == [-1.0]
        @test allpaths(itp, 0.0, Val{1}, :right) == [-2.0]
        @test_throws ErrorException itp(0.0, nothing, Val{2}, nothing, :left)
    end
    rev = SciMLBase.HermiteInterpolation(
        [1.0, 1.0, 0.0], [[1.0], [2.0], [2exp(-1)]], [[-1.0], [-2.0], [-2exp(-1)]]
    )
    @test allpaths(rev, 1.0, Val{1}, :left) == [-1.0]
    @test allpaths(rev, 1.0, Val{1}, :right) == [-2.0]
    lin = SciMLBase.LinearInterpolation([0.0, 0.0, 1.0], [[1.0], [2.0], [3.0]])
    @test allpaths(lin, 0.0, Val{1}, :right) == [1.0]
    @test_throws ErrorException lin(0.0, nothing, Val{1}, nothing, :left)

    for itp in dense_interps(
            [0.0, 0.5, 0.5, 1.0], [[1.0], [0.6], [1.6], [1.0]], [[-1.0], [-0.6], [-1.6], [-1.0]]
        )
        @test allpaths(itp, 0.5, Val{0}, :left) == [0.6]
        @test allpaths(itp, 0.5, Val{0}, :right) == [1.6]
        @test allpaths(itp, 0.5, Val{1}, :left) ≈ [-0.6]
        @test allpaths(itp, 0.5, Val{1}, :right) == [-1.6]
    end
    for itp in dense_interps(
            [0.0, 0.5, 0.5, 0.5, 1.0], [[1.0], [0.6], [1.6], [2.6], [1.0]],
            [[-1.0], [-0.6], [-1.6], [-2.6], [-1.0]]
        )
        @test allpaths(itp, 0.5, Val{0}, :right) == [2.6]
        @test allpaths(itp, 0.5, Val{1}, :right) == [-2.6]
    end
    for itp in dense_interps([0.0, 1.0, 1.0], [[1.0], [0.4], [1.4]], [[-1.0], [-0.4], [-1.4]])
        @test allpaths(itp, 1.0, Val{1}, :left) ≈ [-0.4]
        @test allpaths(itp, 1.0, Val{1}, :right) == [-1.4]
    end
    for itp in dense_interps(
            [0.0, 1.0, 1.0], [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]]
        )
        @test itp(nothing, 1.0, 1, Val{1}, nothing, :right) == 3.0
        @test itp(nothing, 1.0, 1, Val{1}, nothing, :left) == 1.0
    end

    fwd = SciMLBase.LinearInterpolation([-1.0, -0.0], [[1.0], [2.0]])
    @test allpaths(fwd, 0.0, Val{0}, :left) == [2.0]
    @test allpaths(fwd, 0.0, Val{1}, :left) == [1.0]
    bwd = SciMLBase.LinearInterpolation([1.0, 0.0], [[1.0], [2.0]])
    @test allpaths(bwd, -0.0, Val{0}, :left) == [2.0]
    @test allpaths(bwd, -0.0, Val{1}, :left) == [-1.0]
end

@testset "Hermite derivatives at saved interval boundaries" begin
    hermite_types = (
        SciMLBase.HermiteInterpolation,
        (t, u, du) -> SciMLBase.BasicInterpolation(t, u, du, true),
    )
    for make_interp in hermite_types
        scalar = make_interp([0.0, 1.0, 1.0], Float32[0, 1, 2], Float32[1, 1, 3])
        @test (@inferred oop(scalar, 0.5, nothing, Val{1}, :left)) === 1.0
        @test (@inferred oop(scalar, 1.0, nothing, Val{1}, :left)) === 1.0
        @test (@inferred oop(scalar, 1.0, nothing, Val{1}, :right)) === 3.0
    end

    for make_interp in hermite_types, times in ([0.0, 1.0, 1.0], Float32[0, 1, 1])
        states = [Float32[0, 0], Float32[1, 3], Float32[2, 4]]
        left_slope = Float32[1, 3]
        right_slope = Float32[3, 2]
        slopes = [right_slope, left_slope, right_slope]
        interp = make_interp(times, states, slopes)
        left_interval = make_interp(times[1:2], states[1:2], slopes[1:2])
        right_interval = make_interp(
            [times[end], 2 * times[end]], [states[end], states[end] + right_slope],
            [right_slope, right_slope]
        )
        for (side, interval, slope) in (
                (:left, left_interval, left_slope), (:right, right_interval, right_slope),
            )
            expected = oop(interval, 1.0, nothing, Val{1}, side)
            result = oop(interp, 1.0, nothing, Val{1}, side)
            batch = only(oop(interp, [1.0], nothing, Val{1}, side).u)
            @test result isa Vector{Float64}
            @test result == batch == expected == slope
            @test oop(interp, 1.0, 2, Val{1}, side) === expected[2]
            @test interp(nothing, 1.0, 2, Val{1}, nothing, side) === expected[2]
            slice = oop(interp, 1.0, [2, 1], Val{1}, side)
            @test slice isa Vector{Float32}
            @test slice == oop(interval, 1.0, [2, 1], Val{1}, side) == slope[[2, 1]]
            unbuffered_slice = interp(nothing, 1.0, [2, 1], Val{1}, nothing, side)
            @test unbuffered_slice isa Vector{Float64}
            @test unbuffered_slice == interval(nothing, 1.0, [2, 1], Val{1}, nothing, side) ==
                slope[[2, 1]]

            out = zeros(Float32, 2)
            interp(out, 1.0, nothing, Val{1}, nothing, side)
            @test out == expected
            result[1] = 9
            @test slopes == [Float32[3, 2], Float32[1, 3], Float32[3, 2]]
            batch[2] = 9
            @test slopes == [Float32[3, 2], Float32[1, 3], Float32[3, 2]]
            @test oop(interp, 1.0, nothing, Val{1}, side) == expected
            @test oop(interp, 0.5, nothing, Val{1}, side) == [0.5, 3.25]
        end
    end

    for make_interp in hermite_types
        times = [0.0, 1.0, 1.0]
        states = [[[0.0], [0.0]], [[1.0], [2.0]], [[2.0], [3.0]]]
        slopes = [[[1.0], [2.0]], [[1.0], [2.0]], [[3.0], [4.0]]]
        interp = make_interp(times, states, slopes)
        expected = [[3.0], [4.0]]
        for result in (
                oop(interp, 1.0, nothing, Val{1}, :right),
                only(oop(interp, [1.0], nothing, Val{1}, :right).u),
                oop(interp, 1.0, [1, 2], Val{1}, :right),
            )
            @test result == expected
            result[1][1] = 9
            @test slopes[end] == expected
            @test oop(interp, 1.0, nothing, Val{1}, :right) == expected
        end
        for idxs in (nothing, [1, 2]), batched in (false, true)
            out = [[0.0], [0.0]]
            interp(
                batched ? [out] : out, batched ? [1.0] : 1.0, idxs, Val{1}, nothing, :right
            )
            @test out == expected
            out[1][1] = 9
            @test slopes[end] == expected
        end
    end
end

@testset "Hermite derivative batches of integer states" begin
    for make_interp in (
            SciMLBase.HermiteInterpolation,
            (t, u, du) -> SciMLBase.BasicInterpolation(t, u, du, true),
        )
        for (state, slope) in ((1, 0.5), ([1, 2], [0.5, 1.5]))
            interp = make_interp([0.0], [state], [slope])
            @test oop(interp, 0.0, nothing, Val{1}, :left) == slope
            @test only(oop(interp, [0.0], nothing, Val{1}, :left).u) == slope
        end
        interp = make_interp([0.0], [[1, 2]], [[0.5, 1.5]])
        @test only(oop(interp, [0.0], 2, Val{1}, :left).u) === 1.5
        @test only(oop(interp, [0.0], nothing, Val{0}, :left).u) isa Vector{Int}
    end
end

@testset "Constant derivatives have one shape at nodes and on intervals" begin
    for state in (5.0, [1.0 2.0; 3.0 4.0])
        expected = zeros(length(state))
        for (times, time, side) in (
                ([0.0], 0.0, :left),
                ([0.0, 1.0, 1.0], 1.0, :right),
                ([0.0, 1.0, 1.0], 0.5, :left),
            )
            interp = SciMLBase.ConstantInterpolation(times, fill(state, length(times)))
            result = oop(interp, time, nothing, Val{1}, side)
            @test result isa Vector{Float64}
            @test result == expected
            @test interp(nothing, time, 1, Val{1}, nothing, side) == [0.0]

            out = state isa Number ? fill(state) : copy(state)
            interp(out, time, nothing, Val{1}, nothing, side)
            @test all(iszero, out)
        end
    end
end
