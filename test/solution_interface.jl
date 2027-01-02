using Test, SciMLBase
using ConstructionBase: setproperties
using JLArrays: JLArray, GPUArrays
using LinearAlgebra
using RecursiveArrayTools: DiffEqArray
using StaticArrays
import SymbolicIndexingInterface
using SymbolicIndexingInterface:
    ParameterTimeseriesCollection, ParameterTimeseriesIndex, SymbolCache, Timeseries,
    get_parameter_timeseries_collection,
    is_observed, is_parameter_timeseries, is_variable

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

@testset "integer save_idxs state mapping" begin
    syms = [:x, :y, :z]
    sc = SymbolCache(syms, [], :t)
    prob = ODEProblem(ODEFunction((u, p, t) -> -u; sys = sc), [1.0, 2.0, 3.0], (0.0, 1.0))
    ts = [0.0, 1.0]
    for idx in eachindex(syms)
        expected = [prob.u0[idx], prob.u0[idx] / 2]
        for selection in (idx, [idx], syms[idx])
            save_idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selection)
            @test save_idxs == (selection isa Vector ? [idx] : idx)
            @test ss.state_map == Dict(idx => 1)
            @test SciMLBase.get_saved_state_idxs(ss) == [idx]
            us = save_idxs isa Int ? expected : [[v] for v in expected]
            sol = SciMLBase.build_solution(prob, nothing, ts, us; saved_subsystem = ss)
            @test sol[syms[idx]] == expected
        end
    end
end

@testset "SavedStateView exposes originating solution via symbolic_container" begin
    seen_sols = Any[]
    function obs(::Expr, u, p, t)
        push!(seen_sols, SymbolicIndexingInterface.symbolic_container(u))
        return 2 * u[1] + t
    end
    f = ODEFunction((u, p, t) -> [2.0, -3.0]; sys = SavedObservations(), observed = obs)
    prob = ODEProblem(f, [1.0, 9.0], (0.0, 1.0))
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:x])
    sol1 = SciMLBase.build_solution(
        prob, nothing, [0.0, 1.0], [[1.0], [3.0]];
        saved_subsystem = ss, interp = SciMLBase.LinearInterpolation([0.0, 1.0], [[1.0], [3.0]]),
    )
    sol2 = SciMLBase.build_solution(
        prob, nothing, [0.0, 1.0], [[2.0], [5.0]];
        saved_subsystem = ss, interp = SciMLBase.LinearInterpolation([0.0, 1.0], [[2.0], [5.0]]),
    )
    @test sol1[:twice_x] == [2.0, 7.0]
    @test sol1[:twice_x, 2] == 7.0
    @test sol1(0.5; idxs = :twice_x) == 4.5
    @test sol1([0.0, 1.0]; idxs = :twice_x).u == [2.0, 7.0]
    @test length(seen_sols) == 6
    @test all(s -> s === sol1, seen_sols)

    empty!(seen_sols)
    @test sol2[:twice_x] == [4.0, 11.0]
    @test sol2(0.5; idxs = :twice_x) == 7.5
    @test length(seen_sols) == 3
    @test all(s -> s === sol2, seen_sols)
end

struct SlotMixedSystem end
SymbolicIndexingInterface.symbolic_container(::SlotMixedSystem) =
    SymbolCache([:x, :y], [:d], :t; timeseries_parameters = Dict(:d => ParameterTimeseriesIndex(1, 1)))
SymbolicIndexingInterface.timeseries_parameter_index(::SlotMixedSystem, ::Integer) =
    error("integer state indices are not time-series parameter names")
SymbolicIndexingInterface.is_observed(::SlotMixedSystem, sym) = sym === :xd
Base.getproperty(::SlotMixedSystem, sym::Symbol) =
    sym === :xd ? :(x + d) : throw(ArgumentError("Unknown observation $sym"))
function SymbolicIndexingInterface.get_all_timeseries_indexes(::SlotMixedSystem, sym::Symbol)
    sym === :d && return Set([1])
    sym === :xd && return Set([SymbolicIndexingInterface.ContinuousTimeseries(), 1])
    return Set([SymbolicIndexingInterface.ContinuousTimeseries()])
end
function SciMLBase.create_parameter_timeseries_collection(::SlotMixedSystem, p, tspan)
    return ParameterTimeseriesCollection((DiffEqArray([Float64[p[1]]], [Float64(first(tspan))]),), copy(p))
end
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::SlotMixedSystem, params::Vector{Float64}, update::Pair
    )
    params[1] = only(last(update))
    return params
end

mutable struct CountingDespecializedParams{P}
    params::P
    calls::Int
end
function SymbolicIndexingInterface.with_concrete_parameters(
        f, p::CountingDespecializedParams, args...
    )
    p.calls += 1
    return f(p.params, args...)
end

@testset "saved_slot exposes saved timeseries index on projected views" begin
    @test SciMLBase.saved_slot([1.0, 2.0]) === nothing
    @test (@inferred SciMLBase.saved_slot([1.0, 2.0])) === nothing

    seen = Tuple{Union{Nothing, Int}, Any, Float64, Float64}[]
    inferred_slots = Bool[]
    function obs(expr::Expr, u, p, t)
        s = SciMLBase.saved_slot(u)
        push!(inferred_slots, Base.return_types(SciMLBase.saved_slot, (typeof(u),)) in ([Int], [Nothing]))
        val = expr == :(2 * y) ? u[2] : u[1]
        push!(seen, (s, SymbolicIndexingInterface.symbolic_container(u), val, t))
        return 2 * val + t
    end
    f = ODEFunction((u, p, t) -> [2.0, -3.0]; sys = SavedObservations(), observed = obs)
    ts = [0.0, 1.0, 1.0, 2.0]
    us = [[1.0], [3.0], [3.0], [5.0]]
    prob = ODEProblem(f, [1.0, 9.0], (0.0, 2.0))
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:x])
    sol = SciMLBase.build_solution(
        prob, nothing, ts, us;
        saved_subsystem = ss, interp = SciMLBase.LinearInterpolation(ts, us),
    )

    @test SymbolicIndexingInterface.state_values(sol, 2) isa Vector{Float64}

    # Whole series and colon
    empty!(seen)
    empty!(inferred_slots)
    @test sol[:twice_x] == [2.0, 7.0, 7.0, 12.0]
    @test getindex.(seen, 1) == [1, 2, 3, 4]
    @test all(x -> x[2] === sol, seen)
    @test all(inferred_slots)

    empty!(seen)
    @test sol[:twice_x, :] == [2.0, 7.0, 7.0, 12.0]
    @test getindex.(seen, 1) == [1, 2, 3, 4]

    # Identical (state, time) duplicate boundary slots
    empty!(seen)
    @test sol[:twice_x, 2] == 7.0
    @test sol[:twice_x, 3] == 7.0
    @test getindex.(seen, 1) == [2, 3]
    @test seen[1][3:4] == seen[2][3:4] == (3.0, 1.0)

    # CartesianIndex
    empty!(seen)
    @test sol[:twice_x, CartesianIndex(3)] == 7.0
    @test getindex.(seen, 1) == [3]

    # Reversed/duplicate integer vector, range, boolean mask
    empty!(seen)
    @test sol[:twice_x, [4, 3, 2, 1, 3]] == [12.0, 7.0, 7.0, 2.0, 7.0]
    @test getindex.(seen, 1) == [4, 3, 2, 1, 3]

    empty!(seen)
    @test sol[:twice_x, 2:3] == [7.0, 7.0]
    @test getindex.(seen, 1) == [2, 3]

    empty!(seen)
    @test sol[:twice_x, BitVector([false, true, true, false])] == [7.0, 7.0]
    @test getindex.(seen, 1) == [2, 3]

    # Mixed observed getters (tuple, named tuple via getsym)
    empty!(seen)
    @test sol[(:x, :twice_x), [3, 2]] == [(3.0, 7.0), (3.0, 7.0)]
    @test getindex.(seen, 1) == [3, 2]

    empty!(seen)
    @test sol[(:x, :twice_x), 3] == (3.0, 7.0)
    @test getindex.(seen, 1) == [3]

    empty!(seen)
    @test SymbolicIndexingInterface.getsym(sol, (a = :x, b = :twice_x))(sol, [3, 2]) ==
        [(a = 3.0, b = 7.0), (a = 3.0, b = 7.0)]
    @test getindex.(seen, 1) == [3, 2]

    # Non-saved / interpolated queries return nothing (and infer Nothing)
    empty!(seen)
    empty!(inferred_slots)
    @test sol(1.0; idxs = :twice_x) == 7.0
    @test sol([0.5, 1.0]; idxs = :twice_x).u == [4.5, 7.0]
    @test SymbolicIndexingInterface.getsym(sol, :twice_x)(
        SymbolicIndexingInterface.ProblemState(; u = [3.0, 9.0], p = SciMLBase.NullParameters(), t = 1.0)
    ) == 7.0
    @test all(x -> x[1] === nothing, seen)
    @test all(inferred_slots)

    # SymbolCache Expr observer with full-state compact=false receives plain Vector
    full_types = DataType[]
    function obs_typed(::Expr, u::Vector{Float64}, p, t)
        push!(full_types, typeof(u))
        return 2 * u[1] + t
    end
    f_full = ODEFunction((u, p, t) -> [2.0, -3.0]; sys = SavedObservations(), observed = obs_typed)
    prob_full = ODEProblem(f_full, [1.0, 9.0], (0.0, 2.0))
    ss_perm = SciMLBase.SavedSubsystem(prob_full, prob_full.p, [2, 1])
    sol_perm = SciMLBase.build_solution(
        prob_full, nothing, [0.0, 1.0], [[9.0, 1.0], [6.0, 3.0]]; saved_subsystem = ss_perm
    )
    @test sol_perm[:twice_x] == [2.0, 7.0]
    @test sol_perm[:twice_x, 2] == 7.0
    @test !isempty(full_types) && all(T -> T === Vector{Float64}, full_types)

    # Non-observed getters on partial SavedSubsystem are not wrapped in SavedSolutionGetter
    g_x = SymbolicIndexingInterface.getsym(sol, :x)
    g_t = SymbolicIndexingInterface.getsym(sol, :t)
    @test !(g_x isa SciMLBase.SavedSolutionGetter)
    @test !(g_t isa SciMLBase.SavedSolutionGetter)
    @test g_x(sol) == [1.0, 3.0, 3.0, 5.0]
    @test g_x(sol, 2) == 3.0
    @test g_t(sol) == ts
    if pkgversion(SymbolicIndexingInterface) >= v"0.3.57"
        g_x_inb = SymbolicIndexingInterface.getsym(sol, :x; inbounds = true)
        @test !(g_x_inb isa SciMLBase.SavedSolutionGetter)
        @test g_x_inb(sol, 2) == 3.0
    end

    # Reused observed getter called inside a callback / NotTimeseries provider sees nothing
    g_obs = SymbolicIndexingInterface.getsym(sol, :twice_x)
    @test g_obs isa SciMLBase.SavedSolutionGetter
    empty!(seen)
    @test g_obs(
        SymbolicIndexingInterface.ProblemState(; u = [3.0, 9.0], p = SciMLBase.NullParameters(), t = 1.0)
    ) == 7.0
    @test seen[end][1] === nothing

    # Omitted state reads throw ArgumentError on whole, scalar, and selected queries
    @test_throws ArgumentError sol[:y]
    @test_throws ArgumentError sol[:twice_y]
    @test_throws ArgumentError sol[:twice_y, 2]
    @test_throws ArgumentError sol[:twice_y, [2, 3]]

    # Mixed continuous + discrete parameter timeseries (IndexerMixedTimeseries)
    seen_mixed = Tuple{Union{Nothing, Int}, Float64, Float64}[]
    mix_obs = (sym, u, p, t) -> begin
        push!(seen_mixed, (SciMLBase.saved_slot(u), Float64(u[1]), Float64(t)))
        return u[1] + p[1]
    end
    f_mix = ODEFunction((u, p, t) -> [1.0, 0.0]; sys = SlotMixedSystem(), observed = mix_obs)
    prob_mix = ODEProblem(f_mix, [0.0, 0.0], (0.0, 2.0), [10.0])
    _, ss_mix = SciMLBase.get_save_idxs_and_saved_subsystem(prob_mix, [:x, :d])
    sol_mix = SciMLBase.build_solution(prob_mix, nothing, ts, us; saved_subsystem = ss_mix)
    SciMLBase.save_discretes!(sol_mix, 0.0, [10.0], 1)
    SciMLBase.save_discretes!(sol_mix, 1.0, [20.0], 1)
    SciMLBase.save_discretes!(sol_mix, 2.0, [30.0], 1)
    g_d_sol = SymbolicIndexingInterface.getsym(sol_mix, :d)
    @test !(g_d_sol isa SciMLBase.SavedSolutionGetter)
    g_d_prob = SymbolicIndexingInterface.getsym(prob_mix, :d)
    buf_d = zeros(2)
    @test g_d_prob(buf_d, sol_mix, 3:4) === buf_d
    @test buf_d == [20.0, 30.0]
    @test sol_mix[:xd] == [11.0, 23.0, 23.0, 35.0]
    @test getindex.(seen_mixed, 1) == [1, 2, 3, 4]
    empty!(seen_mixed)
    @test sol_mix[:xd, [3, 2]] == [23.0, 23.0]
    @test getindex.(seen_mixed, 1) == [3, 2]

    all_state_idxs, ss_all_saved = SciMLBase.get_save_idxs_and_saved_subsystem(prob_mix, [:x, :y, :d])
    @test ss_all_saved === nothing
    @test all_state_idxs == [1, 2]
    @test SciMLBase.get_save_idxs_and_saved_subsystem(prob_mix, [2, :d, :x]) ==
        ([2, 1], nothing)

    full_state_idxs, ss_full_states = SciMLBase.get_save_idxs_and_saved_subsystem(prob_mix, [:x, :y])
    @test full_state_idxs == [1, 2]
    @test SciMLBase.get_saved_state_idxs(ss_full_states) == [1, 2]
    sol_full_states = SciMLBase.build_solution(
        prob_mix, nothing, [0.0, 1.0], [[1.0, 9.0], [3.0, 6.0]];
        saved_subsystem = ss_full_states,
    )
    @test SymbolicIndexingInterface.state_values(sol_full_states, 2) == [3.0, 6.0]

    # Scalar saved state values exercise SavedSlotScalar getindex and slot forwarding
    us_scalar = [1.0, 3.0, 3.0, 5.0]
    ss_scalar = SciMLBase.SavedSubsystem(prob, prob.p, 1)
    sol_s = SciMLBase.build_solution(prob, nothing, ts, us_scalar; saved_subsystem = ss_scalar)
    empty!(seen)
    @test sol_s[(:x, :twice_x), [3, 2]] == [(3.0, 7.0), (3.0, 7.0)]
    @test getindex.(seen, 1) == [3, 2]

    # Zero saved states with scalar u0 rejects omitted reads cleanly
    f_scalar = ODEFunction((u, p, t) -> 1.0; sys = SavedObservations(), observed = obs)
    prob_scalar = ODEProblem(f_scalar, 1.0, (0.0, 2.0))
    ss_scalar_full = SciMLBase.SavedSubsystem(prob_scalar, prob_scalar.p, 1)
    sol_scalar_full = SciMLBase.build_solution(
        prob_scalar, nothing, [0.0, 1.0], [2.0, 5.0];
        saved_subsystem = ss_scalar_full,
    )
    @test SymbolicIndexingInterface.state_values(sol_scalar_full, 2) == 5.0

    _, ss_empty = SciMLBase.get_save_idxs_and_saved_subsystem(prob_scalar, Int[])
    sol_scalar = SciMLBase.build_solution(
        prob_scalar, nothing, [0.0, 1.0, 1.0], [Float64[], Float64[], Float64[]];
        saved_subsystem = ss_empty,
    )
    @test SymbolicIndexingInterface.state_values(sol_scalar, 2) == 1.0
    @test_throws ArgumentError sol_scalar[:twice_x, 2]

    prob_vec_empty = ODEProblem(
        ODEFunction((u, p, t) -> [1.0]; sys = SavedObservations(), observed = obs),
        [1.0], (0.0, 2.0),
    )
    _, ss_vec_empty = SciMLBase.get_save_idxs_and_saved_subsystem(prob_vec_empty, Int[])
    sol_vec_empty = SciMLBase.build_solution(
        prob_vec_empty, nothing, [0.0, 1.0], [Float64[], Float64[]];
        saved_subsystem = ss_vec_empty,
    )
    @test SymbolicIndexingInterface.state_values(sol_vec_empty, 2) == [1.0]
    SymbolicIndexingInterface.state_values(sol_vec_empty, 1)[1] = 313.0
    @test SymbolicIndexingInterface.state_values(sol_vec_empty, 2) == [1.0]
    @test prob_vec_empty.u0 == [1.0]

    for u0 in ((2.0, 9.0), nothing)
        prob_empty = ODEProblem(f, u0, (0.0, 1.0))
        _, ss_empty = SciMLBase.get_save_idxs_and_saved_subsystem(prob_empty, Int[])
        sol_empty = SciMLBase.build_solution(
            prob_empty, nothing, [0.0, 1.0], [Float64[], Float64[]];
            saved_subsystem = ss_empty,
        )
        @test SymbolicIndexingInterface.state_values(sol_empty, 2) === u0
    end

    # A partial read allocates an index buffer and a state buffer, not a sample copy
    syms = [Symbol(:x, i) for i in 1:1000]
    prob_big = ODEProblem(
        ODEFunction((u, p, t) -> u; sys = SymbolCache(syms, Symbol[], :t)),
        zeros(1000), (0.0, 1.0),
    )
    _, ss_big = SciMLBase.get_save_idxs_and_saved_subsystem(prob_big, syms[1:999])
    sol_big = SciMLBase.build_solution(
        prob_big, nothing, [0.0], [ones(999)]; saved_subsystem = ss_big
    )
    read_bytes(sol) = @allocated SymbolicIndexingInterface.state_values(sol, 1)
    read_bytes(sol_big)
    @test read_bytes(sol_big) < 2.5 * sizeof(prob_big.u0)
    @test SymbolicIndexingInterface.state_values(sol_big, 1) == [ones(999); 0.0]

    # Array-state read inside a mixed getter returns unwrapped Vector{Float64}
    empty!(seen)
    res_arr = sol[([1], :twice_x), [3, 2]]
    @test res_arr == [([3.0], 7.0), ([3.0], 7.0)]
    @test all(r -> r[1] isa Vector{Float64}, res_arr)
    @test getindex.(seen, 1) == [3, 2]

    # Non-materialization on larger solution: scalar/small selection calls obs only for selected slots
    n_big = 200
    ts_big = collect(range(0.0, 1.0; length = n_big))
    us_big = [[Float64(i)] for i in 1:n_big]
    sol_big = SciMLBase.build_solution(prob, nothing, ts_big, us_big; saved_subsystem = ss)
    empty!(seen)
    @test sol_big[:twice_x, 2] == 2 * 2.0 + ts_big[2]
    @test length(seen) == 1
    @test seen[1][1] == 2
    empty!(seen)
    @test sol_big[:twice_x, [3, 2]] == [2 * 3.0 + ts_big[3], 2 * 2.0 + ts_big[2]]
    @test length(seen) == 2
    @test getindex.(seen, 1) == [3, 2]

    # Partial-state SymbolCache Expr passes plain unwrapped Vector{Float64}
    part_types = DataType[]
    f_sc = ODEFunction(
        (u, p, t) -> [2.0, -3.0];
        sys = SymbolCache([:x, :y], [], :t),
        observed = (expr, u, p, t) -> begin
            push!(part_types, typeof(u))
            return 2 * u[1] + t
        end,
    )
    prob_sc = ODEProblem(f_sc, [1.0, 9.0], (0.0, 2.0))
    _, ss_sc = SciMLBase.get_save_idxs_and_saved_subsystem(prob_sc, [:x])
    sol_sc = SciMLBase.build_solution(prob_sc, nothing, ts, us; saved_subsystem = ss_sc)
    @test sol_sc[:(2x + t)] == [2.0, 7.0, 7.0, 12.0]
    @test sol_sc[:(2x + t), 3] == 7.0
    @test !isempty(part_types) && all(T -> T === Vector{Float64}, part_types)

    # Full-state SavedSubsystem does not wrap getsym in SavedSolutionGetter
    ss_all = SciMLBase.SavedSubsystem(prob_full, prob_full.p, [1, 2])
    sol_all = SciMLBase.build_solution(
        prob_full, nothing, [0.0, 1.0], [[1.0, 9.0], [3.0, 6.0]]; saved_subsystem = ss_all
    )
    @test !(SymbolicIndexingInterface.getsym(sol_all, :twice_x) isa SciMLBase.SavedSolutionGetter)

    # DespecializedParameters batching barrier crosses once per batch
    cp = CountingDespecializedParams(SciMLBase.NullParameters(), 0)
    dp = SciMLBase.DespecializedParameters(cp)
    prob_dp = ODEProblem(f, [1.0, 9.0], (0.0, 2.0), dp)
    _, ss_dp = SciMLBase.get_save_idxs_and_saved_subsystem(prob_dp, [:x])
    sol_dp = SciMLBase.build_solution(
        prob_dp, nothing, ts, us;
        saved_subsystem = ss_dp, interp = SciMLBase.LinearInterpolation(ts, us),
    )
    empty!(seen)
    cp.calls = 0
    @test sol_dp[:twice_x] == [2.0, 7.0, 7.0, 12.0]
    @test cp.calls == 1
    @test getindex.(seen, 1) == [1, 2, 3, 4]

    empty!(seen)
    cp.calls = 0
    @test sol_dp[:twice_x, [4, 3, 2]] == [12.0, 7.0, 7.0]
    @test cp.calls == 1
    @test getindex.(seen, 1) == [4, 3, 2]

    empty!(seen)
    cp.calls = 0
    @test sol_dp[:twice_x, BitVector([false, true, true, false])] == [7.0, 7.0]
    @test cp.calls == 1
    @test getindex.(seen, 1) == [2, 3]
end

struct SlotArrSym end
SymbolicIndexingInterface.symbolic_type(::SlotArrSym) = SymbolicIndexingInterface.ArraySymbolic()

struct SlotArrSys end
SymbolicIndexingInterface.symbolic_container(::SlotArrSys) = SymbolCache([:x, :y], [], :t)
SymbolicIndexingInterface.is_variable(::SlotArrSys, ::SlotArrSym) = true
SymbolicIndexingInterface.variable_index(::SlotArrSys, ::SlotArrSym) = [1]
SymbolicIndexingInterface.is_observed(::SlotArrSys, sym) = sym === :obs
Base.getproperty(::SlotArrSys, sym::Symbol) =
    sym === :obs ? :(1 * x) : throw(ArgumentError("Unknown observation $sym"))
SymbolicIndexingInterface.get_all_timeseries_indexes(::SlotArrSys, sym) =
    Set([SymbolicIndexingInterface.ContinuousTimeseries()])

struct SlotDirectSol{U, T, P, SS} <: SciMLBase.AbstractTimeseriesSolution{Float64, 2, U}
    u::U
    t::T
    prob::P
    saved_subsystem::SS
end
SymbolicIndexingInterface.state_values(s::SlotDirectSol, i::Integer) = s.u[i]
SymbolicIndexingInterface.state_values(s::SlotDirectSol) = s.u

struct SlotDecodedSol{U, T, P, SS} <: SciMLBase.AbstractTimeseriesSolution{Float64, 2, U}
    u::U
    t::T
    prob::P
    saved_subsystem::SS
    decoded::Vector{Vector{Float64}}
    bulk_hits::Base.RefValue{Int}
    cart_hits::Base.RefValue{Int}
end
SymbolicIndexingInterface.state_values(s::SlotDecodedSol) = (s.bulk_hits[] += 1; s.decoded)
SymbolicIndexingInterface.state_values(s::SlotDecodedSol, i::CartesianIndex) =
    (s.cart_hits[] += 1; s.decoded[only(Tuple(i))])
SymbolicIndexingInterface.state_values(s::SlotDecodedSol, i::Integer) =
    error("unexpected integer state_values($i)")

@testset "saved_slot reused getter, bulk indexing, and custom state_values" begin
    # Finding 2: reused getter carries the invoking solution alongside its slot
    seen_reuse = Tuple{Any, Union{Nothing, Int}}[]
    obs_reuse = (sym, u, p, t) -> begin
        sc = SymbolicIndexingInterface.symbolic_container(u)
        sl = SciMLBase.saved_slot(u)
        push!(seen_reuse, (sc, sl))
        return sl === nothing ? u[1] : sc.u[sl][1]
    end
    f_r = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = SavedObservations(), observed = obs_reuse)
    prob_r = ODEProblem(f_r, [1.0, 9.0], (0.0, 2.0))
    _, ss_r = SciMLBase.get_save_idxs_and_saved_subsystem(prob_r, [:x])
    sol_a = SciMLBase.build_solution(prob_r, nothing, [0.0, 1.0], [[1.0], [2.0]]; saved_subsystem = ss_r)
    sol_b = SciMLBase.build_solution(
        prob_r, nothing, [0.0, 1.0, 1.0], [[1.0], [3.0], [5.0]]; saved_subsystem = ss_r
    )
    g_a = SymbolicIndexingInterface.getsym(sol_a, :twice_x)
    g_b = SymbolicIndexingInterface.getsym(sol_b, :twice_x)

    empty!(seen_reuse)
    @test g_a(sol_b, 3) == 5.0
    @test seen_reuse == [(sol_b, 3)]

    empty!(seen_reuse)
    @test g_a(sol_b) == [1.0, 3.0, 5.0]
    @test getindex.(seen_reuse, 2) == [1, 2, 3]
    @test all(x -> x[1] === sol_b, seen_reuse)

    empty!(seen_reuse)
    @test g_a(sol_b, [3, 2]) == [5.0, 3.0]
    @test getindex.(seen_reuse, 2) == [3, 2]
    @test all(x -> x[1] === sol_b, seen_reuse)

    empty!(seen_reuse)
    @test g_a(sol_a, 2) == 2.0
    @test seen_reuse == [(sol_a, 2)]

    empty!(seen_reuse)
    @test g_b(sol_b, 3) == 5.0
    @test seen_reuse == [(sol_b, 3)]

    # Finding 3: mixed array-symbolic + observed getter preserves bulk JLArray indexing
    seen_arr = Union{Nothing, Int}[]
    obs_arr = (sym, u, p, t) -> (push!(seen_arr, SciMLBase.saved_slot(u)); 2.0)
    f_arr = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = SlotArrSys(), observed = obs_arr)
    prob_arr = ODEProblem(f_arr, JLArray([1.0, 9.0]), (0.0, 2.0))
    ss_arr = SciMLBase.SavedSubsystem(prob_arr, prob_arr.p, [1])
    sol_arr = SlotDirectSol(
        [JLArray([1.0]), JLArray([3.0]), JLArray([5.0])],
        [0.0, 1.0, 1.0], prob_arr, ss_arr
    )
    GPUArrays.allowscalar(false)
    @test sol_arr[SlotArrSym(), 2] isa JLArray
    @test Array(sol_arr[SlotArrSym(), 2]) == [3.0]
    @test sol_arr[:obs, 2] == 2.0

    empty!(seen_arr)
    r_mix = sol_arr[(SlotArrSym(), :obs), 2]
    @test r_mix[1] isa JLArray
    @test Array(r_mix[1]) == [3.0]
    @test r_mix[2] == 2.0
    @test seen_arr == [2]

    empty!(seen_arr)
    r_batch = sol_arr[(SlotArrSym(), :obs), [3, 2]]
    @test length(r_batch) == 2
    @test r_batch[1][1] isa JLArray && Array(r_batch[1][1]) == [5.0]
    @test r_batch[2][1] isa JLArray && Array(r_batch[2][1]) == [3.0]
    @test getindex.(r_batch, 2) == [2.0, 2.0]
    @test seen_arr == [3, 2]

    # Finding 4: custom state_values(sol) and state_values(sol, ::CartesianIndex) are preserved
    seen_dec = Union{Nothing, Int}[]
    obs_dec = (sym, u, p, t) -> (push!(seen_dec, SciMLBase.saved_slot(u)); u[1])
    f_dec = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = SavedObservations(), observed = obs_dec)
    prob_dec = ODEProblem(f_dec, [0.0, 0.0], (0.0, 1.0))
    ss_dec = SciMLBase.SavedSubsystem(prob_dec, prob_dec.p, [1])
    sol_dec = SlotDecodedSol(
        [[99.0], [98.0]],
        [0.0, 1.0], prob_dec, ss_dec,
        [[0.0], [2.0]], Ref(0), Ref(0)
    )
    empty!(seen_dec)
    @test sol_dec[:twice_x] == [0.0, 2.0]
    @test sol_dec.bulk_hits[] == 1
    @test seen_dec == [1, 2]

    empty!(seen_dec)
    @test sol_dec[:twice_x, CartesianIndex(2)] == 2.0
    @test sol_dec.cart_hits[] == 1
    @test seen_dec == [2]
end
