using ModelingToolkit, OrdinaryDiffEq, RecursiveArrayTools, StochasticDiffEq, Test
using StochasticDiffEq
using OrdinaryDiffEqRosenbrock: Rodas4
using OrdinaryDiffEqBDF: DFBDF
using SymbolicIndexingInterface
using ModelingToolkit: t_nounits as t, D_nounits as D
using Plots: Plots, plot

### Tests on non-layered model (everything should work). ###

@testset "Basic indexing" begin
    @parameters a b c d
    @variables s1(t) s2(t)

    eqs = [
        D(s1) ~ a * s1 / (1 + s1 + s2) - b * s1,
        D(s2) ~ +c * s2 / (1 + s1 + s2) - d * s2,
    ]

    @mtkcompile population_model = System(eqs, t)

    # Tests on ODEProblem.
    u0 = [s1 => 2.0, s2 => 1.0]
    p = [a => 2.0, b => 1.0, c => 1.0, d => 1.0]
    tspan = (0.0, 1000000.0)
    oprob = ODEProblem(population_model, [u0; p], tspan)
    sol = solve(oprob, Rodas4())

    @test sol[s1] == sol[population_model.s1] == sol[:s1]
    @test sol[s2] == sol[population_model.s2] == sol[:s2]
    @test sol[s1][end] ≈ 1.0
    @test_throws Exception sol[a]
    @test_throws Exception sol[population_model.a]
    @test_throws Exception sol[:a]

    Plots.unicodeplots()
    f = ODEFunction((u, p, t) -> -u, analytic = (u0, p, t) -> u0 * exp(-t))

    # scalar
    ode = ODEProblem(f, 1.0, (0.0, 1.0))
    sol = solve(ode, Tsit5())
    @test_nowarn plot(sol)
    @test_nowarn plot(sol; plot_analytic = true)

    # vector
    ode = ODEProblem(f, [1.0, 2.0], (0.0, 1.0))
    sol = solve(ode, Tsit5())
    @test_nowarn plot(sol)
    @test_nowarn plot(sol; plot_analytic = true)

    # matrix
    ode = ODEProblem(f, [1.0 2.0; 3.0 4.0], (0.0, 1.0))
    sol = solve(ode, Tsit5())
    @test_nowarn plot(sol)
    @test_nowarn plot(sol; plot_analytic = true)

    # Tests on SDEProblem
    noiseeqs = [
        0.1 * s1,
        0.1 * s2,
    ]
    @named noisy_population_model = SDESystem(population_model, noiseeqs)
    noisy_population_model = complete(noisy_population_model)
    sprob = SDEProblem(noisy_population_model, [u0; p], (0.0, 100.0))
    sol = solve(sprob, ImplicitEM())

    @test sol[s1] == sol[noisy_population_model.s1] == sol[:s1]
    @test sol[s2] == sol[noisy_population_model.s2] == sol[:s2]
    @test_throws Exception sol[a]
    @test_throws Exception sol[noisy_population_model.a]
    @test_throws Exception sol[:a]
    @test_nowarn sol(0.5, idxs = noisy_population_model.s1)
    ### Tests on layered model (some things should not work). ###

    @parameters σ ρ β
    @variables x(t) y(t) z(t)

    eqs = [
        D(x) ~ σ * (y - x),
        D(y) ~ x * (ρ - z) - y,
        D(z) ~ x * y - β * z,
    ]

    @named lorenz1 = System(eqs, t)
    @named lorenz2 = System(eqs, t)

    @parameters γ
    @variables a(t) α(t)
    connections = [
        0 ~ lorenz1.x + lorenz2.y + a * γ,
        α ~ 2lorenz1.x + a * γ,
    ]
    @mtkcompile sys = System(connections, t, [a, α], [γ], systems = [lorenz1, lorenz2])

    u0 = [
        lorenz1.x => 1.0,
        lorenz1.y => 0.0,
        lorenz1.z => 0.0,
        lorenz2.x => 0.0,
        lorenz2.y => 1.0,
        lorenz2.z => 0.0,
    ]

    p = [
        lorenz1.σ => 10.0,
        lorenz1.ρ => 28.0,
        lorenz1.β => 8 / 3,
        lorenz2.σ => 10.0,
        lorenz2.ρ => 28.0,
        lorenz2.β => 8 / 3,
        γ => 2.0,
    ]

    tspan = (0.0, 100.0)
    prob = ODEProblem(sys, [u0; p], tspan)
    sol = solve(prob, Rodas4())

    @test_throws ArgumentError sol[x]
    @test in(
        sol[lorenz1.x], [
            getindex.(sol.u, i)
                for i in 1:length(unknowns(sol.prob.f.sys))
        ]
    )
    @test_throws KeyError sol[:x]

    ### Non-symbolic indexing tests
    @test sol[:, 1] isa AbstractVector
    @test sol[:, 1:2] isa AbstractDiffEqArray
    @test sol[:, [1, 2]] isa AbstractDiffEqArray

    sol1 = sol(0.0:1.0:10.0)
    @test sol1.u isa Vector
    @test first(sol1.u) isa Vector
    @test length(sol1.u) == 11
    @test length(sol1.t) == 11

    sol2 = sol(0.1)
    @test sol2 isa Vector
    @test length(sol2) == length(unknowns(sys))
    @test first(sol2) isa Real

    sol3 = sol(0.0:1.0:10.0, idxs = [lorenz1.x, lorenz2.x])

    sol7 = sol(0.0:1.0:10.0, idxs = [2, 1])
    @test sol7.u isa Vector
    @test first(sol7.u) isa Vector
    @test length(sol7.u) == 11
    @test length(sol7.t) == 11
    @test collect(sol7[t]) ≈ sol3.t
    @test collect(sol7[t, 1:5]) ≈ sol3.t[1:5]

    sol8 = sol(0.1, idxs = [2, 1])
    @test sol8 isa Vector
    @test length(sol8) == 2
    @test first(sol8) isa Real

    sol9 = sol(0.0:1.0:10.0, idxs = 2)
    @test sol9.u isa Vector
    @test first(sol9.u) isa Real
    @test length(sol9.u) == 11
    @test length(sol9.t) == 11
    @test collect(sol9[t]) ≈ sol3.t
    @test collect(sol9[t, 1:5]) ≈ sol3.t[1:5]

    sol10 = sol(0.1, idxs = 2)
    @test sol10 isa Real
end

@testset "Plot idxs" begin
    @variables x(t) y(t)
    @parameters p
    @mtkcompile sys = System([D(x) ~ x * t, D(y) ~ y - p * x], t)
    prob = ODEProblem(sys, [x => 1.0, y => 2.0, p => 1.0], (0.0, 1.0))
    sol = solve(prob, Tsit5())

    plotfn(t, u) = (t, 2u)
    all_idxs = [
        x, x + p * y, t, (plotfn, 0, 1), (plotfn, t, 1), (plotfn, 0, x),
        (plotfn, t, x), (plotfn, t, p * y),
    ]
    sym_idxs = [
        :x, :t, (plotfn, :t, 1), (plotfn, 0, :x),
        (plotfn, :t, :x),
    ]
    for idx in Iterators.flatten((all_idxs, sym_idxs))
        @test_nowarn plot(sol; idxs = idx)
        @test_nowarn plot(sol; idxs = [idx])
    end
    for idx in Iterators.flatten(
            (
                Iterators.product(all_idxs, all_idxs), Iterators.product(sym_idxs, sym_idxs),
            )
        )
        @test_nowarn plot(sol; idxs = collect(idx))
        if !(idx[1] isa Tuple || idx[2] isa Tuple)
            @test_nowarn plot(sol; idxs = idx)
        end
    end
end

@testset "Saved subsystem" begin
    @testset "Purely continuous ODE/DAE/SDE-solutions" begin
        @variables x(t) y(t)
        @parameters p
        @mtkcompile sys = System([D(x) ~ x + p * y, D(y) ~ 2p + x^2], t)
        @test length(unknowns(sys)) == 2
        xidx = variable_index(sys, x)
        prob = ODEProblem(sys, [x => 1.0, y => 1.0, p => 0.5], (0.0, 5.0))

        @test SciMLBase.SavedSubsystem(sys, prob.p, nothing) === nothing
        @test SciMLBase.SavedSubsystem(sys, prob.p, variable_symbols(sys)) === nothing
        @test begin
            ss1 = SciMLBase.SavedSubsystem(sys, prob.p, [x])
            ss2 = SciMLBase.SavedSubsystem(sys, prob.p, [xidx])
            ss1.state_map == ss2.state_map
        end

        ode_sol = solve(prob, Tsit5(); save_idxs = [x])

        @mtkcompile sys = System([D(x) ~ x + p * y, 1 ~ sin(y) + cos(x)], t)
        xidx = variable_index(sys, x)
        prob = DAEProblem(
            sys,
            [
                D(x) => x + p * y, D(y) => 1 / sqrt(1 - (1 - cos(x))^2),
                x => 1.0, y => asin(1 - cos(x)), p => 2.0,
            ],
            (0.0, 1.0); build_initializeprob = false
        )
        dae_sol = solve(prob, DFBDF(); save_idxs = [x])

        @brownians a b
        @mtkcompile sys = System([D(x) ~ x + p * y + x * a, D(y) ~ 2p + x^2 + y * b], t)
        xidx = variable_index(sys, x)
        prob = SDEProblem(sys, [x => 1.0, y => 2.0, p => 2.0], (0.0, 1.0))
        sde_sol = solve(prob, SOSRI(); save_idxs = [x])

        for sol in [ode_sol, dae_sol, sde_sol]
            prob = sol.prob
            subsys = sol.saved_subsystem
            xvals = sol[x]
            xidx = variable_index(prob, x)
            @test sol[x] == xvals
            @test is_parameter(sol, p)
            @test parameter_index(sol, p) == parameter_index(sys, p)
            @test any(isequal(p), parameter_symbols(sol))
            @test is_independent_variable(sol, t)

            tmp = copy(prob.u0)
            tmp[xidx] = xvals[2]
            @test state_values(sol, 2) == tmp
            @test state_values(sol) == [state_values(sol, i) for i in 1:length(sol)]
        end
    end

    @testset "ODE with callbacks" begin
        @variables x(t) y(t)
        @parameters p
        @discretes q(t) r(t) s(t) u(t)
        evs = [
            ModelingToolkit.SymbolicDiscreteCallback(
                0.1, [q ~ Pre(q) + 1, s ~ Pre(s) - 1];
                discrete_parameters = [q, s], iv = t
            )
            ModelingToolkit.SymbolicDiscreteCallback(
                0.1, [r ~ 2Pre(r), u ~ Pre(u) / 2];
                discrete_parameters = [r, u], iv = t
            )
        ]
        @mtkcompile sys = System(
            [D(x) ~ x + p * y, D(y) ~ 2p + x], t, [x, y, q, r, s, u],
            [p], discrete_events = evs
        )
        @test length(unknowns(sys)) == 2
        @test length(parameters(sys)) == 5
        @test is_timeseries_parameter(sys, q)
        @test is_timeseries_parameter(sys, r)
        xidx = variable_index(sys, x)
        qidx = parameter_index(sys, q)
        qpidx = timeseries_parameter_index(sys, q)
        ridx = parameter_index(sys, r)
        rpidx = timeseries_parameter_index(sys, r)
        sidx = parameter_index(sys, s)
        uidx = parameter_index(sys, u)

        prob = ODEProblem(
            sys, [x => 1.0, y => 1.0, p => 0.5, q => 0.0, r => 1.0, s => 10.0, u => 4096.0],
            (0.0, 5.0)
        )

        states = variable_symbols(sys)
        @test SciMLBase.SavedSubsystem(sys, prob.p, [states; q; r; s; u]) === nothing
        ss = SciMLBase.SavedSubsystem(sys, prob.p, [reverse(states); q; r; s; u])
        @test SciMLBase.get_saved_state_idxs(ss) == [2, 1]
        sswf = SciMLBase.SavedSubsystemWithFallback(ss, sys)
        @test timeseries_parameter_index(sswf, q) == qpidx
        @test timeseries_parameter_index(sswf, r) == rpidx

        sol = solve(prob; save_idxs = [x, q, r])
        xvals = sol[x]
        @test SciMLBase.get_saved_state_idxs(sol.saved_subsystem) == [xidx]
        qvals = sol.ps[q]
        rvals = sol.ps[r]
        @test sol[x] == xvals

        @test all(Base.Fix1(is_parameter, sol), [p, q, r, s, u])
        @test all(Base.Fix1(is_timeseries_parameter, sol), [q, r])
        @test all(!Base.Fix1(is_timeseries_parameter, sol), [s, u])
        @test timeseries_parameter_index(sol, q) ==
            ParameterTimeseriesIndex(qpidx.timeseries_idx, (1, 1))
        @test timeseries_parameter_index(sol, r) ==
            ParameterTimeseriesIndex(rpidx.timeseries_idx, (1, 1))
        @test sol[q] == qvals
        @test sol[r] == rvals
    end

    @testset "SavedSubsystemWithFallback" begin
        @variables x(t) y(t)
        @parameters p
        @discretes q(t) r(t) s(t) u(t)
        evs = [
            ModelingToolkit.SymbolicDiscreteCallback(
                0.1, [q ~ Pre(q) + 1, s ~ Pre(s) - 1];
                discrete_parameters = [q, s], iv = t
            )
            ModelingToolkit.SymbolicDiscreteCallback(
                0.1, [r ~ 2Pre(r), u ~ Pre(u) / 2];
                discrete_parameters = [r, u], iv = t
            )
        ]
        @mtkcompile sys = System(
            [D(x) ~ x + p * y, D(y) ~ 2p + x^2], t, [x, y, q, r, s, u],
            [p], discrete_events = evs
        )
        prob = ODEProblem(
            sys, [x => 1.0, y => 1.0, p => 0.5, q => 0.0, r => 1.0, s => 10.0, u => 4096.0],
            (0.0, 5.0)
        )
        ss = SciMLBase.SavedSubsystem(sys, prob.p, [x, q, s, r])
        @test SciMLBase.get_saved_state_idxs(ss) == [variable_index(sys, x)]
        sswf = SciMLBase.SavedSubsystemWithFallback(ss, sys)
        xidx = variable_index(sys, x)
        qidx = parameter_index(sys, q)
        qpidx = timeseries_parameter_index(sys, q)
        ridx = parameter_index(sys, r)
        rpidx = timeseries_parameter_index(sys, r)
        sidx = parameter_index(sys, s)
        uidx = parameter_index(sys, u)
        @test qpidx.timeseries_idx in ss.identity_partitions
        @test !(rpidx.timeseries_idx in ss.identity_partitions)
        @test timeseries_parameter_index(sswf, q) == timeseries_parameter_index(sys, q)
        @test timeseries_parameter_index(sswf, s) == timeseries_parameter_index(sys, s)

        ptc = SciMLBase.create_parameter_timeseries_collection(sswf, prob.p, prob.tspan)
        origptc = SciMLBase.create_parameter_timeseries_collection(sys, prob.p, prob.tspan)

        @test ptc[qpidx.timeseries_idx] == origptc[qpidx.timeseries_idx]
        @test eltype(ptc[rpidx.timeseries_idx].u) <: SciMLBase.TupleOfArraysWrapper
        vals = SciMLBase.get_saveable_values(sswf, prob.p, qpidx.timeseries_idx)
        origvals = SciMLBase.get_saveable_values(sys, prob.p, qpidx.timeseries_idx)
        @test typeof(vals) == typeof(origvals)
        @test !(vals isa SciMLBase.TupleOfArraysWrapper)

        vals = SciMLBase.get_saveable_values(sswf, prob.p, rpidx.timeseries_idx)
        @test vals isa SciMLBase.TupleOfArraysWrapper
        @test vals.x isa Tuple{Vector{Float64}}
        @test vals.x[1][1] == prob.ps[r]

        vals[(1, 1)] = 2prob.ps[r]
        newp = with_updated_parameter_timeseries_values(
            sswf,
            parameter_values(ptc), rpidx.timeseries_idx => vals
        )
        @test newp[ridx] == 2prob.ps[r]
    end

    @testset "get_save_idxs_and_saved_subsystem" begin
        @variables x(t) y(t)
        @parameters p
        @discretes q(t) r(t) s(t) u(t)
        evs = [
            ModelingToolkit.SymbolicDiscreteCallback(
                0.1, [q ~ Pre(q) + 1, s ~ Pre(s) - 1];
                discrete_parameters = [q, s], iv = t
            )
            ModelingToolkit.SymbolicDiscreteCallback(
                0.1, [r ~ 2Pre(r), u ~ Pre(u) / 2];
                discrete_parameters = [r, u], iv = t
            )
        ]
        @mtkcompile sys = System(
            [D(x) ~ x + p * y, D(y) ~ 2p + x^2], t, [x, y, q, r, s, u],
            [p], discrete_events = evs
        )
        prob = ODEProblem(
            sys, [x => 1.0, y => 1.0, p => 0.5, q => 0.0, r => 1.0, s => 10.0, u => 4096.0],
            (0.0, 5.0)
        )

        _idxs, _ss = @inferred SciMLBase.get_save_idxs_and_saved_subsystem(prob, nothing)
        @test _idxs === _ss === nothing
        _idxs, _ss = @inferred SciMLBase.get_save_idxs_and_saved_subsystem(prob, 1)
        @test _idxs == 1
        @test _ss isa SciMLBase.SavedSubsystem
        _idxs, _ss = @inferred SciMLBase.get_save_idxs_and_saved_subsystem(prob, [1])
        @test _idxs == [1]
        @test _ss isa SciMLBase.SavedSubsystem
        _idxs, _ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, x)
        xidx = variable_index(prob, x)
        @test _idxs == xidx
        @test _ss isa SciMLBase.SavedSubsystem
        _idxs, _ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [x])
        @test _idxs == [xidx]
        @test _ss isa SciMLBase.SavedSubsystem
        _idxs, _ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [x, q])
        @test _idxs == [xidx]
        @test _ss isa SciMLBase.SavedSubsystem
        _idxs, _ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [q])
        @test _idxs == Int[]
        @test _ss isa SciMLBase.SavedSubsystem
    end

    # https://github.com/SciML/SciMLBase.jl/issues/1454
    @testset "symbolic save_idxs selecting all states" begin
        @variables x(t) = 1.0 y(t) = 1.0 z(t) = 1.0
        @parameters a = 1.5 b = 1.0 c = 3.0 d = 1.0
        @mtkcompile sys = System(
            [D(x) ~ a * x - b * x * y, D(y) ~ -c * y + d * x * z, D(z) ~ x - z], t
        )
        prob = ODEProblem(sys, [], (0.0, 1.0))
        xidx = variable_index(sys, x)
        yidx = variable_index(sys, y)
        zidx = variable_index(sys, z)

        # Only selections in the original order can omit the subsystem metadata.
        for (si, expected) in (
                ([:x, :y, :z], [xidx, yidx, zidx]),
                ([:z, :y, :x], [zidx, yidx, xidx]),
                ([x, y, z], [xidx, yidx, zidx]),
                ([z, y, x], [zidx, yidx, xidx]),
            )
            _idxs, _ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, si)
            @test _idxs == expected
            @test eltype(_idxs) == Int
            if expected == [1, 2, 3]
                @test _ss === nothing
            else
                @test SciMLBase.get_saved_state_idxs(_ss) == expected
            end
        end

        function saved_state_series(sol, idx)
            ss = SciMLBase.get_saved_subsystem(sol)
            pos = ss === nothing ? idx :
                findfirst(==(idx), SciMLBase.get_saved_state_idxs(ss))
            return map(u -> u[pos], sol.u)
        end

        full = solve(prob, Tsit5(); saveat = 0.1)
        # all states, natural order
        sol = solve(prob, Tsit5(); saveat = 0.1, save_idxs = [:x, :y, :z])
        @test sol.u[end] == [full[x][end], full[y][end], full[z][end]]
        @test sol[x] == saved_state_series(sol, xidx)
        @test sol[z] == saved_state_series(sol, zidx)
        # all states, permuted order must be preserved
        solr = solve(prob, Tsit5(); saveat = 0.1, save_idxs = [:z, :y, :x])
        @test solr.u[end] == [full[z][end], full[y][end], full[x][end]]
        # Indexing must return the saved column. A separate full solve can
        # differ by 1 ULP at saveat points, so compare trajectories with ≈.
        @test solr[x] == saved_state_series(solr, xidx)
        @test solr[z] == saved_state_series(solr, zidx)
        @test solr[x] ≈ full[x]
        @test solr[z] ≈ full[z]
        @test solr[x] != solr[z]
        # `Num` selection of all states
        soln = solve(prob, Tsit5(); saveat = 0.1, save_idxs = [x, y, z])
        @test soln.u[end] == [full[x][end], full[y][end], full[z][end]]

        # regressions: subset, single symbol, and integer selections still work
        subset = solve(prob, Tsit5(); saveat = 0.1, save_idxs = [:x, :z])
        @test subset.u[end] == [full[x][end], full[z][end]]
        single = solve(prob, Tsit5(); saveat = 0.1, save_idxs = :x)
        @test single.u[end] == full[x][end]
        ints = solve(prob, Tsit5(); saveat = 0.1, save_idxs = [1, 2, 3])
        @test ints.u[end] == full.u[end]

        # non-state expression is still rejected
        @test_throws Exception SciMLBase.get_save_idxs_and_saved_subsystem(
            prob, [x + y]
        )

        # Mixed integer + symbol selection of all states must still translate,
        # preserving order (adjacent path to pure-symbolic all-vars; #1454).
        mixed = [:x, yidx, :z]
        _idxs, _ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, mixed)
        @test _idxs == [xidx, yidx, zidx]
        @test eltype(_idxs) == Int
        if _idxs == [1, 2, 3]
            @test _ss === nothing
        else
            @test SciMLBase.get_saved_state_idxs(_ss) == _idxs
        end
        solm = solve(prob, Tsit5(); saveat = 0.1, save_idxs = mixed)
        @test solm.u[end] == [full[x][end], full[y][end], full[z][end]]
    end

    # https://github.com/SciML/DifferentialEquations.jl/issues/1036
    @testset "observed save_idxs is rejected with a dedicated error" begin
        @variables x(t) = 1.0 y(t) = 1.0 obs(t)
        @parameters p = 0.5
        @mtkcompile sys = System(
            [D(x) ~ x + p * y, D(y) ~ 2p + x, obs ~ x + y], t
        )
        @test is_observed(sys, obs)
        @test !is_variable(sys, obs)
        prob = ODEProblem(sys, [], (0.0, 1.0))
        @test is_observed(prob, obs)

        err = try
            SciMLBase.get_save_idxs_and_saved_subsystem(prob, [obs])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("observed", msg)
        @test occursin("1036", msg)
        @test occursin("SavingCallback", msg)

        err_solve = try
            solve(prob, Tsit5(); save_idxs = [obs], saveat = 0.1)
            nothing
        catch e
            e
        end
        @test err_solve isa ArgumentError
        @test occursin("observed", sprint(showerror, err_solve))

        # Mixed observed + state is also rejected (no silent partial save).
        err_mixed = try
            SciMLBase.get_save_idxs_and_saved_subsystem(prob, [x, obs])
            nothing
        catch e
            e
        end
        @test err_mixed isa ArgumentError
        @test occursin("observed", sprint(showerror, err_mixed))

        # Full-state solve still exposes observed via solution indexing.
        full = solve(prob, Tsit5(); saveat = 0.1)
        @test full[obs] ≈ full[x] .+ full[y]

        # Symbolic state save_idxs still works.
        sol = solve(prob, Tsit5(); save_idxs = [x], saveat = 0.1)
        @test sol[x] ≈ full[x]
    end
end

@testset "Interpolation after final discrete save" begin
    @variables x(t) y(t)
    @parameters start
    @mtkcompile sys = System([D(x) ~ y, y ~ ifelse(t < start, 1.0, 2.0)], t) additional_passes = [ModelingToolkit.IfLifting]
    prob = ODEProblem(sys, [x => 0.0, start => 0.5], (0.0, 1.0))
    sol = solve(prob)
    @test sol(0.6, idxs = y) ≈ 2.0
end
