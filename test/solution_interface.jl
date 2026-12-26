using Test, SciMLBase
using ConstructionBase: setproperties
using LinearAlgebra
using RecursiveArrayTools: DiffEqArray
using StaticArrays
import SymbolicIndexingInterface
using SymbolicIndexingInterface:
    ParameterTimeseriesCollection, ParameterTimeseriesIndex, SymbolCache, Timeseries,
    get_parameter_timeseries_collection,
    is_observed, is_parameter_timeseries, is_variable, state_values

struct ConvertibleRetcode
    value::ReturnCode.T
end

Base.convert(::Type{ReturnCode.T}, retcode::ConvertibleRetcode) = retcode.value

@testset "getindex" begin
    u = rand(1)
    @test SciMLBase.build_linear_solution(nothing, u, zeros(1), nothing)[] == u[]
end

@testset "Symbolic queries on projected state samples" begin
    f = ODEFunction((u, p, t) -> [2.0, -3.0]; sys = SymbolCache([:x, :y], [], :t))
    prob = ODEProblem(f, [1.0, 9.0], (0.0, 1.0))
    for selection in ([1], [2], [2, 1])
        _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selection)
        states = [u[selection] for u in ([1.0, 9.0], [3.0, 6.0])]
        sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], states; saved_subsystem = ss)
        @test sol(0.0; idxs = 1) == states[1][1]
        @test sol(1.0) == states[2]
        for (i, sym, vals) in ((1, :x, [1.0, 3.0]), (2, :y, [9.0, 6.0]))
            expr = :(2 * $sym + t)
            if i in selection
                @test sol[expr, 2] == 2 * vals[2] + 1
                @test sol(1.0; idxs = expr) == 2 * vals[2] + 1
                @test sol([1.0]; idxs = expr).u == [2 * vals[2] + 1]
                @test sol(0.5, Val{1}; idxs = sym) == vals[2] - vals[1]
                if pkgversion(SymbolicIndexingInterface) >= v"0.3.57"
                    @test SymbolicIndexingInterface.getsym(sol, sym; inbounds = false)(sol, 2) == vals[2]
                end
                @test sol[sym, 2] == vals[2]
                @test sol(0.5; idxs = sym) ≈ sum(vals) / 2
                @test sol([0.0, 1.0]; idxs = sym).u == vals
                @test sol(1.0; idxs = [sym]) == vals[2:2]
                @test sol([1.0]; idxs = [sym]).u == [vals[2:2]]
            else
                @test SymbolicIndexingInterface.state_values(sol, 2)[i] == prob.u0[i]
                @test_throws ArgumentError sol[expr, 2]
                @test_throws ArgumentError sol(1.0; idxs = expr)
                @test_throws ArgumentError sol([1.0]; idxs = expr)
                if pkgversion(SymbolicIndexingInterface) >= v"0.3.57"
                    @test_throws ArgumentError SymbolicIndexingInterface.getsym(sol, sym; inbounds = false)(sol, 2)
                end
                @test_throws ArgumentError sol[sym]
                @test_throws ArgumentError sol[sym, 2]
                @test_throws ArgumentError sol[sym, 1:2]
                @test_throws ArgumentError sol[sym, [1, 2]]
                @test_throws ArgumentError sol[[:x, :y], 2]
                @test_throws ArgumentError sol([1.0]; idxs = sym)
                @test_throws ArgumentError sol(1.0; idxs = sym)
            end
        end
    end
end

struct SavedObservations end
SymbolicIndexingInterface.symbolic_container(::SavedObservations) = SymbolCache([:x, :y], [], :t)
SymbolicIndexingInterface.is_observed(::SavedObservations, sym) = sym in (:twice_x, :twice_y)
function Base.getproperty(::SavedObservations, sym::Symbol)
    sym === :twice_x && return :(2 * x)
    sym === :twice_y && return :(2 * y)
    throw(ArgumentError("Unknown observation $sym"))
end
SymbolicIndexingInterface.observed(::SavedObservations, sym::Expr) = SymbolicIndexingInterface.observed(SymbolicIndexingInterface.symbolic_container(SavedObservations()), sym)
SymbolicIndexingInterface.get_all_timeseries_indexes(::SavedObservations, sym::Symbol) = Set([SymbolicIndexingInterface.ContinuousTimeseries()])
@testset "Raw columns and observed states" begin
    for selector in ([1], [2, 1], [2], [1, 2])
        f = ODEFunction((u, p, t) -> [2.0, -3.0]; sys = SavedObservations())
        prob = ODEProblem(f, [1.0, 9.0], (0.0, 1.0))
        ss = SciMLBase.SavedSubsystem(prob, prob.p, selector)
        sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [u[selector] for u in ([1.0, 9.0], [3.0, 6.0])]; saved_subsystem = ss)
        A = sol([0.0, 1.0])
        @test A.u == sol.u
        @test sol([1.0]; idxs = Any[1]).u == [[sol.u[2][1]]]
        @test sol([1.0]; idxs = Any[1, :t]).u == [[sol.u[2][1], 1.0]]
        for (sym, i, val, name) in ((:x, 1, [1.0, 3.0], :twice_x), (:y, 2, [9.0, 6.0], :twice_y))
            if i in selector
                @test A[sym] == val
                @test sol[name, 2] == 2 * val[2]
                @test sol(1.0; idxs = name) == 2 * val[2]
                @test sol([0.0, 1.0]; idxs = name).u == 2 .* val
                @test A[name] == 2 .* val
            else
                @test_throws ArgumentError A[sym]
                @test_throws ArgumentError sol[name, 2]
                @test_throws ArgumentError sol([1.0]; idxs = name)
                @test_throws ArgumentError sol(1.0; idxs = name)
                @test_throws ArgumentError A[name]
            end
        end
    end
    obs(::Expr, u::Vector{Float64}, p, t) = 2 * u[1] + t
    f = ODEFunction((u, p, t) -> [2.0, -3.0]; sys = SymbolCache([:x, :y], [], :t), observed = obs)
    prob = ODEProblem(f, [1.0, 9.0], (0.0, 1.0))
    for selector in ([1], [1, 2], [2, 1])
        ss = SciMLBase.SavedSubsystem(prob, prob.p, selector)
        sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [u[selector] for u in ([1.0, 9.0], [3.0, 6.0])]; saved_subsystem = ss)
        expr = :(2 * x + t)
        @test sol[expr, 2] == 7.0
        @test sol([1.0])[expr] == [7.0]
        @test sol(1.0; idxs = expr) == 7.0
        @test sol([1.0]; idxs = expr).u == [7.0]
    end
end

@testset "ReturnCode success classification" begin
    successful = (
        ReturnCode.Success,
        ReturnCode.Terminated,
        ReturnCode.ExactSolutionLeft,
        ReturnCode.ExactSolutionRight,
        ReturnCode.FloatingPointLimit,
        ReturnCode.StalledSuccess,
    )
    unsuccessful = filter(code -> code ∉ successful, instances(ReturnCode.T))

    @test all(SciMLBase.successful_retcode, successful)
    @test all(!SciMLBase.successful_retcode(code) for code in unsuccessful)
    @test ReturnCode.Default in unsuccessful
    @test ReturnCode.Singular in unsuccessful
    @test !SciMLBase.successful_retcode(ReturnCode.Singular)
    @test ReturnCode.Stalled in unsuccessful
    @test SciMLBase.successful_retcode(ConvertibleRetcode(ReturnCode.Success))
    @test !SciMLBase.successful_retcode(ConvertibleRetcode(ReturnCode.MaxIters))
end

struct DownstreamLikeSolution
    retcode::SciMLBase.ReturnCode.T
    payload::Symbol
end

SciMLBase.solution_new_retcode(sol::DownstreamLikeSolution, retcode) =
    DownstreamLikeSolution(retcode, sol.payload)

@testset "solution_new_retcode extension contract" begin
    binding = Base.Docs.Binding(SciMLBase, :solution_new_retcode)
    @test Base.Docs.meta(SciMLBase)[binding].order == [Union{}]

    doc = (@doc SciMLBase.solution_new_retcode)
    @test occursin("Solver packages extend this generic", sprint(show, doc))

    sol = DownstreamLikeSolution(ReturnCode.Default, :payload)
    updated = SciMLBase.solution_new_retcode(sol, ReturnCode.Success)
    @test updated.retcode === ReturnCode.Success
    @test updated.payload === sol.payload
end

@testset "NonlinearSolution retcode type parameter" begin
    u = [1.0, 2.0]
    resid = [0.0, 0.0]
    nlsol = SciMLBase.NonlinearSolution(
        u, resid, nothing, nothing, ReturnCode.Success,
        nothing, nothing, nothing, nothing, nothing
    )
    @test fieldtype(typeof(nlsol), :retcode) === ReturnCode.T
    @test SciMLBase.successful_retcode(nlsol)

    wrapped_retcode = Ref(ReturnCode.MaxIters)
    wrapped_sol = SciMLBase.solution_new_retcode(nlsol, wrapped_retcode)
    @test wrapped_sol.retcode === wrapped_retcode
    @test fieldtype(typeof(wrapped_sol), :retcode) === typeof(wrapped_retcode)

    carried = SciMLBase.solution_new_retcode(nlsol, ConvertibleRetcode(ReturnCode.Success))
    @test fieldtype(typeof(carried), :retcode) === ConvertibleRetcode
    @test SciMLBase.successful_retcode(carried)

    @test fieldtype(
        typeof(SciMLBase.sensitivity_solution(wrapped_sol, u)), :retcode
    ) === typeof(wrapped_retcode)

    # `NonlinearSolution{...}` spelled with the ten non-`RC` parameters still
    # constructs, inferring `RC` from the `retcode` argument.
    compat_sol = SciMLBase.NonlinearSolution{
        Float64, 1, typeof(u), typeof(resid), Nothing, Nothing,
        Any, Nothing, Nothing, Nothing,
    }(
        u, resid, nothing, nothing, ReturnCode.Success, [0.1, 0.2],
        nothing, nothing, nothing, nothing
    )
    @test fieldtype(typeof(compat_sol), :retcode) === ReturnCode.T
    @test compat_sol.original == [0.1, 0.2]
end

struct MockParameterTimeseriesSolution <:
    SciMLBase.AbstractODESolution{Float64, 2, Vector{Vector{Float64}}}
    discretes::ParameterTimeseriesCollection
end

SymbolicIndexingInterface.is_parameter_timeseries(::Type{MockParameterTimeseriesSolution}) =
    Timeseries()
SymbolicIndexingInterface.get_parameter_timeseries_collection(
    sol::MockParameterTimeseriesSolution
) = sol.discretes

@testset "Discrete parameter storage uses the SII interface" begin
    discrete = DiffEqArray([[1.0]], [0.0])
    sol = MockParameterTimeseriesSolution(ParameterTimeseriesCollection((discrete,), ()))

    @test is_parameter_timeseries(sol) == Timeseries()
    @test get_parameter_timeseries_collection(sol) === sol.discretes

    SciMLBase.save_discretes!(sol, 1.0, [2.0], 1)
    @test discrete.t == [0.0, 1.0]
    @test discrete.u == [[1.0], [2.0]]
end

@testset "Holding a discrete without a saved value at the time is an error" begin
    @test SciMLBase.hold_discrete([[1.0], [2.0]], [0.0, 0.5], 0.7).u == [[2.0]]
    caught(f) =
    try
        f()
        nothing
    catch err
        err
    end
    err = caught(() -> SciMLBase.hold_discrete(Vector{Float64}[], Float64[], 0.7))
    @test err isa ErrorException
    @test occursin("none of its values were saved", err.msg)
    err = caught(() -> SciMLBase.hold_discrete([[1.0]], [0.5], 0.2))
    @test err isa ErrorException
    @test occursin("before initial save 0.5", err.msg)
end

struct DiscreteInterpolationSystem{C}
    cache::C
end

SymbolicIndexingInterface.symbolic_container(sys::DiscreteInterpolationSystem) = sys.cache

function SciMLBase.create_parameter_timeseries_collection(::DiscreteInterpolationSystem, p, tspan)
    return ParameterTimeseriesCollection((DiffEqArray([only(p)], [first(tspan)]),), p)
end

function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::DiscreteInterpolationSystem, ::Tuple{Float64}, update::Pair
    )
    return (last(update),)
end

@testset "Discrete parameter interpolation continuity" begin
    cache = SymbolCache([:x], [:p], :t; timeseries_parameters = Dict(:p => ParameterTimeseriesIndex(1, 1)))
    sys = DiscreteInterpolationSystem(cache)
    for prob in (
            ODEProblem(ODEFunction((u, p, t) -> [1.0]; sys), [0.0], (0.0, 3.0), (0.0,)),
            RODEProblem(RODEFunction((u, p, t, W) -> [1.0]; sys), [0.0], (0.0, 3.0), (0.0,)),
        )
        sol = SciMLBase.build_solution(prob, nothing, [0.0, 3.0], [[0.0], [3.0]])
        for (t, p) in [(0.0, 1.0), (1.0, 2.0), (1.0, 3.0), (1.0, 4.0), (2.0, 5.0)]
            SciMLBase.save_discretes!(sol, t, p, 1)
        end

        @test sol(1.0; idxs = :p) == 1.0
        @test sol(2.0; idxs = :p) == 4.0
        times = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
        for (continuity, expected) in (
                (:left, [0.0, 1.0, 1.0, 4.0, 4.0, 5.0]),
                (:right, [1.0, 1.0, 4.0, 4.0, 5.0, 5.0]),
            )
            @test sol(1.0; idxs = [:x, :p], continuity) == [1.0, expected[3]]
            @test sol(2.0; idxs = [:x, :p], continuity) == [2.0, expected[5]]
            @test sol(times; idxs = :p, continuity).u == expected
            @test sol(times; idxs = [:x, :p], continuity).u == [[t, p] for (t, p) in zip(times, expected)]
            sampled = get_parameter_timeseries_collection(sol(times; continuity))
            @test sampled[ParameterTimeseriesIndex(1, 1)] == expected
        end
    end
end

@testset "ODESolution property replacement preserves state metadata" begin
    f = (u, p, t) -> nothing

    null_prob = ODEProblem(f, nothing, (0.0, 1.0))
    null_sol = SciMLBase.build_solution(
        null_prob, :NoAlgorithm, [0.0, 1.0], [nothing, nothing]; interp = nothing
    )
    @test null_sol isa ODESolution{Any, 2}

    for updated in (
            setproperties(null_sol, (retcode = ReturnCode.Success,)),
            SciMLBase.solution_new_retcode(null_sol, ReturnCode.Success),
        )
        @test typeof(updated) === typeof(null_sol)
        @test updated.u === null_sol.u
        @test updated.retcode == ReturnCode.Success
    end

    wrapped_retcode = Ref(ReturnCode.MaxIters)
    wrapped_sol = SciMLBase.solution_new_retcode(null_sol, wrapped_retcode)
    @test wrapped_sol.retcode === wrapped_retcode
    @test fieldtype(typeof(wrapped_sol), :retcode) === typeof(wrapped_retcode)
    @test typeof(setproperties(null_sol, (u = copy(null_sol.u),))) === typeof(null_sol)
    no_saved_states = setproperties(null_sol, (u = nothing,))
    @test no_saved_states isa ODESolution{Any, 2}
    @test no_saved_states.u === nothing

    for u0 in (1.0, [1.0, 2.0])
        prob = ODEProblem(f, u0, (0.0, 1.0))
        sol = SciMLBase.build_solution(
            prob, :NoAlgorithm, [0.0], [deepcopy(u0)]; interp = nothing
        )
        for updated in (
                setproperties(sol, (retcode = ReturnCode.Success,)),
                SciMLBase.solution_new_retcode(sol, ReturnCode.Success),
            )
            @test typeof(updated) === typeof(sol)
            @test updated.u === sol.u
            @test updated.retcode == ReturnCode.Success
        end
        @test typeof(setproperties(sol, (u = copy(sol.u),))) === typeof(sol)
    end
end

@testset "A * sol for AbstractNoTimeSolution" begin
    u = [1.0, -1.0]
    sol = SciMLBase.build_linear_solution(nothing, u, zero(u), nothing)

    # Plain matrix * LinearSolution: forwards to A * sol.u
    A = [1.0 2.0; 3.0 4.0]
    @test A * sol == A * u
    @test norm(A * sol .- A * u) < 1.0e-12

    # Each disambiguator: result must match A * sol.u and not throw ambiguity.
    @test Diagonal([2.0, 3.0]) * sol == Diagonal([2.0, 3.0]) * u
    @test LowerTriangular([1.0 0.0; 2.0 3.0]) * sol ==
        LowerTriangular([1.0 0.0; 2.0 3.0]) * u
    @test UpperTriangular([1.0 2.0; 0.0 3.0]) * sol ==
        UpperTriangular([1.0 2.0; 0.0 3.0]) * u
    v = [0.5, 0.25]
    @test v' * sol == v' * u
    @test transpose(v) * sol == transpose(v) * u

    # StaticMatrix * LinearSolution must not be ambiguous (regression: LinearSolve.jl
    # static_arrays test was triggering MethodError between StaticArrays' and SciMLBase's
    # *(::AbstractMatrix, ::AbstractNoTimeSolution)).
    SA = @SMatrix [1.0 2.0; 3.0 4.0]
    su = @SVector [1.0, -1.0]
    ssol = SciMLBase.build_linear_solution(nothing, su, zero(su), nothing)
    @test SA * ssol == SA * su
end

@testset "plot ODE solution" begin
    f = ODEFunction((u, p, t) -> -u, analytic = (u0, p, t) -> u0 * exp(-t))
    ode = ODEProblem(f, 1.0, (0.0, 1.0))
    sol = SciMLBase.build_solution(ode, :NoAlgorithm, [ode.tspan[begin]], [ode.u0])
    for t in Iterators.drop(range(ode.tspan..., length = 5), 1)
        push!(sol.t, t)
        push!(sol.u, ode.u0)
    end

    int_vars = SciMLBase.interpret_vars(nothing, sol) # nothing = idxs
    plot_vecs,
        labels = SciMLBase.diffeq_to_arrays(
        sol,
        true, # plot_analytic
        true, # denseplot
        10, # plotdensity
        ode.tspan,
        int_vars,
        :identity,
        nothing
    ) # tscale
    @test plot_vecs[2][:, 2] ≈ @. exp(-plot_vecs[1][:, 2])
end

# Regression test for #1335 / OrdinaryDiffEq.jl#3573: under
# RecursiveArrayTools v4 / SciMLBase v3, `length(sol::ODESolution)` is
# `prod(size(sol)) = state_dim * n_timesteps`, not the timestep count.
# `diffeq_to_arrays` was using `end_idx = length(sol)` which then
# blew up on `sol.t[end_idx]` for any multi-state solve. The scalar
# "plot ODE solution" testset above doesn't catch this because
# state_dim == 1. This exercises the multi-state path through the
# Makie extension's `convert_arguments` entry (tspan === nothing,
# denseplot = true).
@testset "plot multi-state ODE solution (length(sol) != length(sol.t))" begin
    f = ODEFunction((du, u, p, t) -> (du .= -u))
    ode = ODEProblem(f, [1.0, 2.0, 3.0], (0.0, 1.0))
    sol = SciMLBase.build_solution(
        ode, :NoAlgorithm, [ode.tspan[begin]], [copy(ode.u0)]
    )
    for t in Iterators.drop(range(ode.tspan..., length = 8), 1)
        push!(sol.t, t)
        push!(sol.u, copy(ode.u0))
    end
    @test length(sol) != length(sol.t)  # 24 vs 8 — the precondition

    int_vars = SciMLBase.interpret_vars(nothing, sol)
    plot_vecs, labels = SciMLBase.diffeq_to_arrays(
        sol,
        false,                # plot_analytic
        true,                 # denseplot — exercises the end_idx path
        10 * length(sol.t),   # plotdensity (matches @recipe default shape)
        nothing,              # tspan === nothing — triggers `end_idx = length(sol)`
        int_vars,
        :identity,
        nothing               # plotat
    )
    @test length(plot_vecs) == 2
    @test length(labels) == 3
    @test all(size(v, 1) > 0 for v in plot_vecs)
end

# #360: check plot dims from transform output, not idxs input arity.
@testset "plot idxs with mixed input arity but matching output dims (#360)" begin
    f = ODEFunction((du, u, p, t) -> (du .= -u))
    t = collect(0.0:0.25:1.0)
    u = [[1.0, 2.0, 10.0 + tt, 20.0 + 2tt] for tt in t]
    ode = ODEProblem(f, u[1], (t[1], t[end]))
    sol = SciMLBase.build_solution(ode, :NoAlgorithm, t, u)

    adder(tt, a, b) = (tt, a + b)
    adder3(tt, a, b) = (tt, a, b)
    g(tt::Float64, x::Float64) = (tt, x)
    dom(tt, x) = (tt, sqrt(x - 2))

    function plot_sparse(idxs)
        int_vars = SciMLBase.interpret_vars(idxs, sol)
        return SciMLBase.diffeq_to_arrays(
            sol, false, false, 100, nothing, int_vars, :identity, nothing
        )
    end

    u3 = [uu[3] for uu in u]
    u3pu4 = [uu[3] + uu[4] for uu in u]

    for idxs in ([3, (adder, 0, 3, 4)], [(0, 3), (adder, 0, 3, 4)])
        plot_vecs, labels = plot_sparse(idxs)
        @test length(plot_vecs) == 2
        @test size(plot_vecs[1], 2) == 2
        @test plot_vecs[1][:, 1] ≈ t
        @test plot_vecs[2][:, 1] ≈ u3
        @test plot_vecs[1][:, 2] ≈ t
        @test plot_vecs[2][:, 2] ≈ u3pu4
        @test labels == ["u[3]", "f(t,u[3],u[4])"]
    end

    _, labels01 = plot_sparse((0, 1))
    @test labels01 == ["u[1]"]

    plot_vecs_g, labels_g = plot_sparse([(g, 0, 3)])
    @test plot_vecs_g[1][:, 1] ≈ t
    @test plot_vecs_g[2][:, 1] ≈ u3
    @test labels_g == ["f(t,u[3])"]

    plot_vecs_dom, labels_dom = plot_sparse([(dom, 0, 3)])
    @test plot_vecs_dom[1][:, 1] ≈ t
    @test plot_vecs_dom[2][:, 1] ≈ sqrt.(u3 .- 2)
    @test labels_dom == ["f(t,u[3])"]

    err = try
        plot_sparse([3, (adder3, 0, 3, 4)])
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("output dimension", sprint(showerror, err))
end

@testset "interpolate empty ODE solution" begin
    f = (u, p, t) -> -u
    ode = ODEProblem(f, 1.0, (0.0, 1.0))
    sol = SciMLBase.build_solution(ode, :NoAlgorithm, [ode.tspan[begin]], [ode.u0])
    @test sol(0.0) == 1.0
    @test sol([0.0, 0.0]) == [1.0, 1.0]
    # test that indexing out of bounds doesn't segfault
    @test_throws ErrorException sol(1)
    @test_throws ErrorException sol(-0.5)
    @test_throws ErrorException sol([0, -0.5, 0])
end

@testset "interpolate with empty idxs" begin
    f = (u, p, t) -> u
    sol1 = SciMLBase.build_solution(
        ODEProblem(f, 1.0, (0.0, 1.0)), :NoAlgorithm, 0.0:0.1:1.0, exp.(0.0:0.1:1.0)
    )
    sol2 = SciMLBase.build_solution(
        ODEProblem(f, [1.0, 2.0], (0.0, 1.0)), :NoAlgorithm,
        0.0:0.1:1.0, vcat.(exp.(0.0:0.1:1.0), 2exp.(0.0:0.1:1.0))
    )
    for sol in [sol1, sol2]
        @test sol(0.15; idxs = []) == Float64[]
        @test sol(0.15; idxs = Int[]) == Float64[]
        @test sol([0.15, 0.25]; idxs = []) == [Float64[], Float64[]]
        @test sol([0.15, 0.25]; idxs = Int[]) == [Float64[], Float64[]]
    end
end

@testset "iterate uses AbstractArray fallback, not container-yielding" begin
    using LinearAlgebra
    f = (u, p, t) -> -u
    ode = ODEProblem(f, [1.0, 2.0], (0.0, 1.0))
    sol = SciMLBase.build_solution(
        ode, :NoAlgorithm, collect(0.0:0.1:1.0),
        [[exp(-t), 2exp(-t)] for t in 0.0:0.1:1.0]
    )
    first_elem, _ = iterate(sol)
    @test !(first_elem isa typeof(sol))
    # `LinearAlgebra.norm(sol)` must not throw `norm_recursive_check`.
    @test isfinite(LinearAlgebra.norm(sol))
    @test sol ≈ sol
end

@testset "solution_new_original_retcode type inference" begin
    # Regression test: `solution_new_original_retcode` must not widen the
    # returned ODESolution's type parameters through the Accessors / setproperties
    # rebuild chain even when callers annotate the `original` argument as the
    # bare `NonlinearSolution` UnionAll (see BoundaryValueDiffEqCore.__build_solution).
    # See https://github.com/SciML/BoundaryValueDiffEq.jl/issues/479.
    f = (u, p, t) -> -u
    ode = ODEProblem(f, [1.0, 2.0], (0.0, 1.0))
    odesol = SciMLBase.build_solution(
        ode, :NoAlgorithm, collect(0.0:0.1:1.0),
        [[exp(-t), 2exp(-t)] for t in 0.0:0.1:1.0],
    )

    # Build a NonlinearSolution whose 7th (O = original) type parameter is
    # pinned to `Any` --- matches NonlinearSolveBase.build_solution_less_specialize.
    u = [1.0, 2.0]
    resid = [0.0, 0.0]
    nlsol = SciMLBase.NonlinearSolution{
        Float64, 1, typeof(u), typeof(resid), Nothing, Nothing,
        Any, Nothing, Nothing, Nothing,
    }(
        u, resid, nothing, nothing, SciMLBase.ReturnCode.Success, [0.1, 0.2],
        nothing, nothing, nothing, nothing
    )

    # Direct concrete call: must be fully inferable.
    @inferred SciMLBase.solution_new_original_retcode(
        odesol, nlsol, SciMLBase.ReturnCode.Success, resid,
    )

    # Caller with bare `::NonlinearSolution` annotation (mimicking BVDE's
    # __build_solution): the inferred return type must NOT collapse to the
    # bare `ODESolution` UnionAll.
    bvde_like(o, n::SciMLBase.NonlinearSolution) = SciMLBase.solution_new_original_retcode(
        o, n, SciMLBase.ReturnCode.Success, n.resid,
    )
    rt_bare = Base.return_types(bvde_like, (typeof(odesol), SciMLBase.NonlinearSolution))[1]
    @test rt_bare !== SciMLBase.ODESolution

    # And when the concrete nlsol type is known at the call site, inference
    # must produce a fully concrete ODESolution type.
    @inferred bvde_like(odesol, nlsol)
end

@testset "save_idxs rejects observed quantities" begin
    # SymbolCache treats Expr as observed (SII). Full MTK observed coverage is
    # in test/downstream/solution_interface.jl.
    sc = SymbolCache([:x, :y], [:p], :t)
    p = [0.5]
    obs = :(x + y)
    @test is_observed(sc, obs)
    @test !is_variable(sc, obs)

    err = try
        SciMLBase.SavedSubsystem(sc, p, [obs])
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("observed", msg)
    @test occursin("1036", msg)
    @test occursin("SavingCallback", msg)

    # Direct helper used by both SavedSubsystem and translate_symbolic_save_idxs.
    err_helper = SciMLBase._invalid_save_idxs_symbol_error(sc, obs)
    @test err_helper isa ArgumentError
    @test occursin("observed", sprint(showerror, err_helper))

    # Non-observed garbage still uses the generic rejection path.
    err3 = try
        SciMLBase.SavedSubsystem(sc, p, [:not_a_state])
        nothing
    catch e
        e
    end
    @test err3 isa ArgumentError
    @test occursin(
        "Can only save variables and timeseries parameters", sprint(showerror, err3)
    )
    @test !occursin("observed variables via `save_idxs`", sprint(showerror, err3))

    # State selection still works.
    ss = SciMLBase.SavedSubsystem(sc, p, [:x])
    @test ss isa SciMLBase.SavedSubsystem
    @test SciMLBase.get_saved_state_idxs(ss) == [1]
end

@testset "Symbolic save_idxs preserve state order" begin
    sys = SymbolCache([:x, :y, :z], [], :t)
    f = ODEFunction((u, p, t) -> -u; sys)
    prob = ODEProblem(f, [1.0, 2.0, 3.0], (0.0, 1.0))
    u = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    for (syms, expected) in (
            ([:x, :y, :z], [1, 2, 3]),
            ([:z, :y, :x], [3, 2, 1]),
            ([:z, :x, :z], [3, 1, 3]),
        )
        idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, syms)
        @test idxs == expected
        if expected == [1, 2, 3]
            @test ss === nothing
        else
            @test SciMLBase.get_saved_state_idxs(ss) == expected
        end
        sol = SciMLBase.build_solution(
            prob, :NoAlgorithm, [0.0, 1.0], [v[idxs] for v in u]; saved_subsystem = ss
        )
        @test sol[:x] == [1.0, 4.0]
        @test sol[:z] == [3.0, 6.0]
    end
end

@testset "Repeated integer save_idxs keep every saved position" begin
    sys = SymbolCache([:x, :y, :z], [], :t)
    prob = ODEProblem(ODEFunction((u, p, t) -> -u; sys), [1.0, 2.0, 3.0], (0.0, 1.0))
    u = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    for (selected, series, pos) in (([3, 3], :z, 2), ([3, 1, 3], :z, 3), ([3, 1], :x, 2))
        idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selected)
        @test SciMLBase.get_saved_state_idxs(ss) == selected
        sol = SciMLBase.build_solution(
            prob, :NoAlgorithm, [0.0, 1.0], [v[idxs] for v in u]; saved_subsystem = ss
        )
        @test sol[series] == [v[pos] for v in sol.u]
    end

    selected = [3, 1, 3]
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selected)
    sol = SciMLBase.build_solution(
        prob, :NoAlgorithm, [0.0, 1.0], [v[selected] for v in u]; saved_subsystem = ss
    )
    @test state_values(sol, 2) == [4.0, 2.0, 6.0]
    selected[1] = 2
    @test SciMLBase.get_saved_state_idxs(ss) == [3, 1, 3]
    returned = SciMLBase.get_saved_state_idxs(ss)
    returned[1] = 2
    @test SciMLBase.get_saved_state_idxs(ss) == [3, 1, 3]
    @test sol[:z] == [3.0, 6.0]
    @test state_values(sol, 2) == [4.0, 2.0, 6.0]

    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, 3)
    sol = SciMLBase.build_solution(prob, :NoAlgorithm, [0.0, 1.0], [3.0, 6.0]; saved_subsystem = ss)
    @test sol[:z] == [3.0, 6.0]
end

struct SaveArraySymbol <: AbstractArray{Symbol, 1}
    elements::Vector{Symbol}
end
Base.size(a::SaveArraySymbol) = size(a.elements)
Base.getindex(a::SaveArraySymbol, i::Int) = a.elements[i]
SymbolicIndexingInterface.symbolic_type(::Type{<:SaveArraySymbol}) = SymbolicIndexingInterface.ArraySymbolic()

struct SaveArraySystem{S, V}
    cache::S
    variables::V
end
SymbolicIndexingInterface.symbolic_container(sys::SaveArraySystem) = sys.cache
SymbolicIndexingInterface.variable_symbols(sys::SaveArraySystem) = sys.variables

@testset "Standalone array symbol selecting every state" begin
    natural = SaveArraySymbol([:x, :y])
    reversed = SaveArraySymbol([:y, :x])
    cache = SymbolCache(
        Dict{Any, Any}(:x => 1, :y => 2, natural => [1, 2], reversed => [2, 1]), [], :t
    )
    sys = SaveArraySystem(cache, [:x, :y])
    prob = ODEProblem(ODEFunction((u, p, t) -> -u; sys), [1.0, 2.0], (0.0, 1.0))

    idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, natural)
    @test idxs == [1, 2]
    @test ss === nothing

    idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, reversed)
    @test idxs == [2, 1]
    @test SciMLBase.get_saved_state_idxs(ss) == [2, 1]
    sol = SciMLBase.build_solution(
        prob, :NoAlgorithm, [0.0, 1.0], [[2.0, 1.0], [5.0, 4.0]]; saved_subsystem = ss
    )
    @test sol[:x] == [1.0, 4.0]
    @test sol[:y] == [2.0, 5.0]

    idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [reversed])
    @test idxs == [2, 1]
    @test SciMLBase.get_saved_state_idxs(ss) == [2, 1]

    idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, :y)
    @test idxs == 2
    @test SciMLBase.get_saved_state_idxs(ss) == [2]
end

mutable struct CountingSystem{S}
    cache::S
    reads::Int
end
SymbolicIndexingInterface.symbolic_container(sys::CountingSystem) = sys.cache
function SymbolicIndexingInterface.is_variable(sys::CountingSystem, sym)
    sys.reads += 1
    return is_variable(sys.cache, sym)
end

@testset "Reading one saved state does not rebuild the state vector" begin
    names = [:x, :y, :z, :w]
    sys = CountingSystem(SymbolCache(names, [], :t), 0)
    prob = ODEProblem(ODEFunction((u, p, t) -> -u; sys), [1.0, 2.0, 3.0, 4.0], (0.0, 1.0))
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:w, :z, :y, :x])
    reads = Int[]
    for nsamples in (2, 40)
        u = [[1.0, 2.0, 3.0, 4.0] .+ k for k in 1:nsamples]
        sol = SciMLBase.build_solution(
            prob, :NoAlgorithm, collect(range(0.0, 1.0; length = nsamples)), u;
            saved_subsystem = ss
        )
        sys.reads = 0
        @test sol[:x] == [v[4] for v in u]
        push!(reads, sys.reads)
        @test sol[:x, 2] == u[2][4]
        @test sol[:y, :] == [v[3] for v in u]
        # The full state is still rebuilt in the original layout.
        @test state_values(sol, 1) == [4.0, 3.0, 2.0, 1.0] .+ 1
    end
    @test reads[1] == reads[2]
end
