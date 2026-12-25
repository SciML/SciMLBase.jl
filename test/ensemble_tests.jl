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
