using Test, SciMLBase, SciMLBase.EnsembleAnalysis
using SciMLBase: RecipesBase
using Logging

EA = SciMLBase.EnsembleAnalysis

@testset "ensemble progress aggregation" begin
    io = IOBuffer()
    logger = ConsoleLogger(io, LogLevel(-1))
    state = SciMLBase.AggregateProgressState(
        Dict{Symbol, Float64}(), 0, 0.0, 0.0, ReentrantLock(), logger
    )
    args = (
        ; level = LogLevel(-1), message = "trajectory", _module = Main,
        group = :test, id = :trajectory, file = "test", line = 1,
        kwargs = (; progress = 0.5),
    )

    @test !SciMLBase._aggregate_progress_filter!(state, args)
    @test occursin("Total", String(take!(io)))
end

recipe_backend_available = hasmethod(RecipesBase.is_key_supported, Tuple{Symbol})
if !recipe_backend_available
    RecipesBase.is_key_supported(::Symbol) = true
end

try
    @testset "EnsembleSummary component selection" begin
        times = [0.0, 1.0]
        prob = ODEProblem((u, p, t) -> u, [2.0, 10.0], (0.0, 1.0))
        states = [[[2.0, 10.0], [4.0, 12.0]], [[4.0, 16.0], [8.0, 20.0]]]
        solutions = map(states) do u
            SciMLBase.build_solution(prob, :NoAlgorithm, times, u; retcode = ReturnCode.Success)
        end
        ensemble = EnsembleSolution(solutions, 0.0, true)
        summary = EnsembleSummary(ensemble, times; quantiles = [0.0, 1.0])

        for (ci_type, widths) in ((:quantile, [3.0, 4.0]), (:SEM, [5.88, 7.84]))
            @testset "$ci_type" begin
                for selector in (2, [2])
                    series = RecipesBase.apply_recipe(
                        Dict{Symbol, Any}(:idxs => selector, :ci_type => ci_type), summary
                    )
                    @test [s.args for s in series] == [(times, [13.0, 16.0])]
                    lower, upper = first(series).plotattributes[:ribbon]
                    @test lower ≈ widths
                    @test upper ≈ widths
                end
                series = RecipesBase.apply_recipe(Dict{Symbol, Any}(:ci_type => ci_type), summary)
                @test [s.args for s in series] == [(times, [3.0, 6.0]), (times, [13.0, 16.0])]
            end
        end
    end
finally
    if !recipe_backend_available
        Base.delete_method(which(RecipesBase.is_key_supported, Tuple{Symbol}))
    end
end

@test hasmethod(RecipesBase.is_key_supported, Tuple{Symbol}) == recipe_backend_available

# tests for https://github.com/SciML/DifferentialEquations.jl/issues/731
# make sure integer inputs work
@test all(EA.componentwise_mean([[1, 1], [2, 2], [3, 3]]) .≈ [2.0, 2.0])
m, v = EA.componentwise_meanvar([[1, 1], [2, 2], [3, 3]])
@test all(m .≈ 2.0)
@test all(v .≈ 1.0)
mx, my, C = EA.componentwise_meancov([[1, 1], [2, 2], [3, 3]], [[3, 3], [2, 2], [1, 1]])
@test all(mx .≈ 2.0)
@test all(my .≈ 2.0)
@test all(C .≈ -1.0)
mx, my,
    C = EA.componentwise_weighted_meancov(
    [[1, 1], [2, 2], [3, 3]],
    [[3, 3], [2, 2], [1, 1]],
    [[1, 1], [2, 2], [1, 1]]
)
@test all(mx .≈ 2.0)
@test all(my .≈ 2.0)
@test all(C .≈ -0.8)

@testset "weighted full-series covariance helpers" begin
    prob = ODEProblem((u, p, t) -> u, 0.0, (0.0, 2.0))
    ts = [0.0, 1.0, 2.0]
    vals = [[1.0, 2.0, 4.0], [2.0, 3.0, 5.0], [4.0, 7.0, 11.0]]
    sols = [
        SciMLBase.build_solution(
            prob, :NoAlgorithm, ts, u; retcode = SciMLBase.ReturnCode.Success
        )
            for u in vals
    ]
    sim = EnsembleSolution(sols, 0.0, true)
    weights = [0.2, 0.3, 0.5]

    step_meancovs = EA.timeseries_steps_meancov(sim)
    @test size(step_meancovs) == (length(ts), length(ts))
    @test all(isapprox.(step_meancovs[2, 3], EA.timestep_meancov(sim, 2, 3)))

    step_covs = EA.timeseries_steps_weighted_meancov(sim, weights)
    @test size(step_covs) == (length(ts), length(ts))
    @test all(isapprox.(step_covs[2, 3], EA.timestep_weighted_meancov(sim, weights, 2, 3)))

    point_meancovs = EA.timeseries_point_meancov(sim, ts[1:2], ts)
    @test size(point_meancovs) == (2, length(ts))
    @test all(isapprox.(point_meancovs[2, 3], EA.timepoint_meancov(sim, ts[2], ts[3])))

    point_covs = EA.timeseries_point_weighted_meancov(sim, weights, ts, ts)
    @test size(point_covs) == (length(ts), length(ts))
    @test all(
        isapprox.(
            point_covs[2, 3], EA.timepoint_weighted_meancov(sim, weights, ts[2], ts[3])
        )
    )
end

# https://github.com/SciML/DifferentialEquations.jl/issues/632
@testset "EnsembleSummary rejects complex-valued trajectories" begin
    prob = ODEProblem((u, p, t) -> u, 1.0 + 0.0im, (0.0, 1.0))
    ts = [0.0, 0.5, 1.0]
    vals = [
        [1.0 + 0.0im, 1.5 + 0.2im, 2.0 + 0.4im],
        [0.5 + 0.1im, 1.0 + 0.3im, 1.5 + 0.5im],
        [1.2 - 0.1im, 1.4 + 0.0im, 1.8 + 0.2im],
    ]
    sols = [
        SciMLBase.build_solution(
            prob, :NoAlgorithm, ts, u; retcode = SciMLBase.ReturnCode.Success
        )
            for u in vals
    ]
    sim = EnsembleSolution(sols, 0.0, true)
    err = try
        EnsembleSummary(sim, ts)
        nothing
    catch e
        e
    end
    @test err isa SciMLBase.ComplexEnsembleSummaryError
    @test occursin("Complex-valued ensemble", sprint(showerror, err))
    # mean/var path remains available without ordering
    m, v = EA.timeseries_point_meanvar(sim, ts)
    @test length(m.u) == length(ts)
end

# https://github.com/SciML/SciMLBase.jl/issues/1654
# Plots normally defines this; the stub lets the recipe run without a backend
RecipesBase.is_key_supported(::Symbol) = true
@testset "EnsembleSummary SEM ribbon for scalar states" begin
    function sem_ribbon(summ)
        series = RecipesBase.apply_recipe(Dict{Symbol, Any}(:ci_type => :SEM), summ)
        return series[1].plotattributes[:ribbon][1]
    end

    ts = [0.0, 0.5, 1.0]
    vals = [[1.0, 2.0, 4.0], [2.0, 3.0, 5.0], [4.0, 7.0, 11.0], [0.5, 1.5, 3.5]]
    N = length(vals)
    prob_s = ODEProblem((u, p, t) -> u, 0.0, (0.0, 1.0))
    prob_v = ODEProblem((u, p, t) -> u, [0.0], (0.0, 1.0))
    build(prob, u) = SciMLBase.build_solution(
        prob, :NoAlgorithm, ts, u; retcode = SciMLBase.ReturnCode.Success
    )
    summ_s = EnsembleSummary(EnsembleSolution([build(prob_s, u) for u in vals], 0.0, true))
    summ_v = EnsembleSummary(
        EnsembleSolution([build(prob_v, [[x] for x in u]) for u in vals], 0.0, true)
    )

    @test summ_s.num_monte == N
    ribbon_s = sem_ribbon(summ_s)
    @test ribbon_s ≈ 1.96 .* sqrt.(summ_s.v.u ./ N)
    @test ribbon_s ≈ sem_ribbon(summ_v)
end

@testset "EnsembleSummary matches the individual timeseries statistics" begin
    function test_summary(summ, meanvar, med, qlow, qhigh)
        for (actual, expected) in zip(
                (summ.u, summ.v, summ.med, summ.qlow, summ.qhigh),
                (meanvar..., med, qlow, qhigh)
            )
            @test typeof(actual) == typeof(expected)
            @test actual.u == expected.u
            @test actual.t == expected.t
        end
    end

    ts = [0.0, 0.5, 1.0]
    scalars = [[1.0, 2.0, 4.0], [2.0, 3.0, 5.0], [4.0, 7.0, 11.0], [0.5, 1.5, 3.5]]
    states = (
        identity,
        x -> Float32(x),
        x -> [x, -2x, x^2],
        x -> [x 2x 3x; -x x^2 1.0],
    )
    quantiles = [0.2, 0.7]
    for state in states
        us = [state.(u) for u in scalars]
        prob = ODEProblem((u, p, t) -> u, us[1][1], (0.0, 1.0))
        sim = EnsembleSolution(
            [
                SciMLBase.build_solution(
                    prob, :NoAlgorithm, ts, u; retcode = SciMLBase.ReturnCode.Success
                ) for u in us
            ], 0.0, true
        )
        for times in (ts, [0.1, 0.25, 0.9], 0.0:0.25:1.0)
            test_summary(
                EnsembleSummary(sim, times; quantiles),
                EA.timeseries_point_meanvar(sim, times),
                EA.timeseries_point_median(sim, times),
                EA.timeseries_point_quantile(sim, quantiles[1], times),
                EA.timeseries_point_quantile(sim, quantiles[2], times)
            )
        end

        # trajectories that are not solutions are compared by saved step
        steps = EnsembleSolution([(; t = ts, u) for u in us], 0.0, true)
        test_summary(
            EnsembleSummary(steps, ts; quantiles),
            EA.timeseries_steps_meanvar(steps),
            EA.timeseries_steps_median(steps),
            EA.timeseries_steps_quantile(steps, quantiles[1]),
            EA.timeseries_steps_quantile(steps, quantiles[2])
        )
    end
end

@testset "componentwise vectors over many trajectories" begin
    sim = EnsembleSolution(
        [(; t = [0.0], u = [u]) for u in (1.0f0, 2.0, 3)], 0.0, true
    )
    @test EA.componentwise_vectors_timestep(sim, 1)::Vector{Float64} == [1.0, 2.0, 3.0]

    sim = EnsembleSolution(
        [(; t = [0.0], u = [u]) for u in (Float32[1, 2], [3.0, 4.0])], 0.0, true
    )
    @test EA.componentwise_vectors_timestep(sim, 1)::Vector{Vector{Float64}} ==
        [[1.0, 3.0], [2.0, 4.0]]

    N = 1000
    sim = EnsembleSolution([(; t = [0.0], u = [Float64(i)]) for i in 1:N], 0.0, true)
    allocated(sim) = @allocated EA.componentwise_vectors_timestep(sim, 1)
    allocated(sim)
    @test allocated(sim) < 2 * sizeof(Float64) * N

    prob = ODEProblem((u, p, t) -> u, 1.0, (0.0, 1.0))
    sim = EnsembleSolution(
        [
            SciMLBase.build_solution(
                prob, :NoAlgorithm, [0.0, 1.0], [i, i + 1];
                retcode = SciMLBase.ReturnCode.Success
            ) for i in 1.0:N
        ], 0.0, true
    )
    allocated_timepoint(sim) = @allocated EA.componentwise_vectors_timepoint(sim, 0.5)
    allocated_timepoint(sim)
    @test allocated_timepoint(sim) < 2 * sizeof(Float64) * N

    vals = collect(1.0:N)
    quantiles = [0.05, 0.95]
    allocated_summary(vals, quantiles) =
        @allocated EA._summary_statistics(vals, 1.0, quantiles)
    allocated_summary(vals, quantiles)
    @test allocated_summary(vals, quantiles) < 5 * sizeof(Float64) * N
end

# an axis whose values are its own indices
struct ShiftedAxis <: AbstractUnitRange{Int}
    first::Int
    length::Int
end
Base.first(ax::ShiftedAxis) = ax.first
Base.last(ax::ShiftedAxis) = ax.first + ax.length - 1
Base.length(ax::ShiftedAxis) = ax.length
Base.axes(ax::ShiftedAxis) = (ax,)
Base.getindex(ax::ShiftedAxis, i::Int) = (checkbounds(ax, i); i)

struct ShiftedVector{T} <: AbstractVector{T}
    data::Vector{T}
    first::Int
end
Base.size(v::ShiftedVector) = size(v.data)
Base.axes(v::ShiftedVector) = (ShiftedAxis(v.first, length(v.data)),)
Base.getindex(v::ShiftedVector, i::Int) = v.data[i - v.first + 1]
Base.setindex!(v::ShiftedVector, x, i::Int) = v.data[i - v.first + 1] = x
# lets comprehensions over a `ShiftedVector` keep its axes, as with OffsetArrays
function Base.similar(::Type{<:Array{T}}, axes::Tuple{ShiftedAxis}) where {T}
    ax = only(axes)
    return ShiftedVector(Vector{T}(undef, length(ax)), first(ax))
end

@testset "offset-indexed trajectory storage, first index $start" for start in (-3, 0)
    prob = ODEProblem((u, p, t) -> u, 1.0, (0.0, 1.0))
    sols = [
        SciMLBase.build_solution(
            prob, :NoAlgorithm, [0.0, 1.0], u; retcode = SciMLBase.ReturnCode.Success
        ) for u in ([1.0, 2.0], [3.0, 5.0])
    ]
    sim = EnsembleSolution(ShiftedVector(sols, start), (2,), 0.0, true, nothing)
    @test EA.componentwise_vectors_timestep(sim, 2)::Vector{Float64} == [2.0, 5.0]
    @test EA.componentwise_vectors_timepoint(sim, 0.5)::Vector{Float64} == [1.5, 4.0]
    @test EA.timepoint_quantile(sim, 0.5, 0.5) == 2.75

    # `EnsembleSummary` reads `sim.u[1]`, so index 1 has to exist
    if start == 0
        summ = EnsembleSummary(sim, [0.0, 1.0])
        @test summ.u.u == summ.med.u == [2.0, 3.5]
        @test summ.qlow.u ≈ [1.1, 2.15]
        @test summ.qhigh.u ≈ [2.9, 4.85]
        @test summ.num_monte == 2
    end
end


@testset "calculate_ensemble_errors with empty u_analytic or u" begin
    prob = ODEProblem((u, p, t) -> u, 1.0, (0.0, 1.0))
    ts = [0.0, 0.5, 1.0]
    make_sol(t, u, u_analytic, errs; p = prob, retcode = SciMLBase.ReturnCode.Success) = begin
        sol = SciMLBase.build_solution(p, :NoAlgorithm, t, u; retcode)
        SciMLBase.build_solution(sol, u_analytic, errs)
    end

    ok1 = make_sol(
        ts, [1.0, 1.5, 2.0], [1.0, 1.4, 1.9],
        Dict(:final => 0.1, :l2 => 0.1, :l∞ => 0.1)
    )
    ok2 = make_sol(
        ts, [1.0, 1.6, 2.2], [1.0, 1.4, 1.9],
        Dict(:final => 0.3, :l2 => 0.2, :l∞ => 0.3)
    )

    # Normal non-empty ensemble still computes exact strong and weak errors
    res_ok = SciMLBase.calculate_ensemble_errors(
        EnsembleSolution([ok1, ok2], 0.0, true); weak_timeseries_errors = true
    )
    @test res_ok.weak_errors[:weak_final] ≈ 0.2
    @test isfinite(res_ok.weak_errors[:weak_l2])
    @test isfinite(res_ok.weak_errors[:weak_l∞])
    @test res_ok.errors[:final] ≈ [0.1, 0.3]
    @test res_ok.error_means[:final] ≈ 0.2
    @test res_ok.error_medians[:final] ≈ 0.2

    # Aborted trajectory with empty u_analytic (e.g. DtLessThanMin)
    aborted_analytic = make_sol(
        [0.0], [1.0], Float64[], Dict{Symbol, Float64}();
        retcode = SciMLBase.ReturnCode.DtLessThanMin
    )
    for sols in ([ok1, aborted_analytic], [aborted_analytic, ok1])
        res = SciMLBase.calculate_ensemble_errors(
            EnsembleSolution(sols, 0.0, false); weak_timeseries_errors = true
        )
        @test isnan(res.weak_errors[:weak_final])
        @test isnan(res.weak_errors[:weak_l2])
        @test isnan(res.weak_errors[:weak_l∞])
        @test length(res.errors[:final]) == 2
        @test any(isnan, res.errors[:final])
        @test isnan(res.error_means[:final])
        @test isnan(res.error_medians[:final])
    end

    # Aborted trajectory with empty u and empty u_analytic (all weak error flags)
    aborted_empty = make_sol(
        Float64[], Float64[], Float64[], Dict{Symbol, Float64}();
        retcode = SciMLBase.ReturnCode.DtLessThanMin
    )
    for sols in ([ok1, aborted_empty], [aborted_empty, ok1], [aborted_empty])
        res = SciMLBase.calculate_ensemble_errors(
            EnsembleSolution(sols, 0.0, false);
            weak_timeseries_errors = true,
            weak_dense_errors = true
        )
        @test isnan(res.weak_errors[:weak_final])
        @test isnan(res.weak_errors[:weak_l2])
        @test isnan(res.weak_errors[:weak_l∞])
        @test isnan(res.weak_errors[:weak_L2])
        @test isnan(res.weak_errors[:weak_L∞])
    end

    # Empty AbstractVectorOfArray u_analytic
    prob_v = ODEProblem((u, p, t) -> u, [1.0], (0.0, 1.0))
    ok_voa = make_sol(
        ts, [[1.0], [1.5], [2.0]], SciMLBase.VectorOfArray([[1.0], [1.4], [1.9]]),
        Dict(:final => 0.1); p = prob_v
    )
    aborted_voa = make_sol(
        [0.0], [[1.0]], SciMLBase.VectorOfArray(Vector{Float64}[]), Dict{Symbol, Float64}();
        p = prob_v, retcode = SciMLBase.ReturnCode.DtLessThanMin
    )
    res_voa = SciMLBase.calculate_ensemble_errors(
        EnsembleSolution([ok_voa, aborted_voa], 0.0, false); weak_timeseries_errors = true
    )
    @test isnan(res_voa.weak_errors[:weak_final])
    @test isnan(res_voa.weak_errors[:weak_l2])
    @test isnan(res_voa.weak_errors[:weak_l∞])
    @test length(res_voa.errors[:final]) == 2
    @test any(isnan, res_voa.errors[:final])

    # Float32 element type preservation
    prob_f32 = ODEProblem((u, p, t) -> u, 1.0f0, (0.0f0, 1.0f0))
    ok_f32 = make_sol(
        Float32[0.0, 0.5, 1.0], Float32[1.0, 1.5, 2.0], Float32[1.0, 1.4, 1.9],
        Dict(:final => 0.1f0); p = prob_f32
    )
    aborted_f32 = make_sol(
        Float32[], Float32[], Float32[], Dict{Symbol, Float32}();
        p = prob_f32, retcode = SciMLBase.ReturnCode.DtLessThanMin
    )
    res_f32 = SciMLBase.calculate_ensemble_errors(
        EnsembleSolution([ok_f32, aborted_f32], 0.0, false); weak_timeseries_errors = true
    )
    @test res_f32.weak_errors[:weak_final] isa Float32
    @test isnan(res_f32.weak_errors[:weak_final])
    @test isnan(res_f32.weak_errors[:weak_l2])
    @test isnan(res_f32.weak_errors[:weak_l∞])
    @test eltype(res_f32.errors[:final]) === Float32
end
