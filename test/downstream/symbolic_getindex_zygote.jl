using ModelingToolkit, OrdinaryDiffEq, SymbolicIndexingInterface, Test, ForwardDiff, SciMLBase
using ModelingToolkit: t_nounits as t, D_nounits as D
using OrdinaryDiffEqBDF: DFBDF
using SciMLSensitivity: InterpolatingAdjoint, ReverseDiffVJP
using StochasticDiffEq: SOSRI
using ChainRulesCore: ChainRulesCore
using Zygote: Zygote
using DifferentiationInterface: DifferentiationInterface
using ADTypes: AutoMooncake
using Mooncake: Mooncake

@testset "Nonlinear solution observed quantity gradients" begin
    @variables x w
    @parameters a
    sys = complete(System([x^2 ~ a], [x], [a]; observed = [w ~ a * x^2 + 2x], name = :sys))
    prob = NonlinearProblem(sys, [x => 3.0, a => 4.0])
    observable = sys.w
    u = [2.0]
    resid = [0.0]

    loss(u, prob) = -3 * SciMLBase.build_solution(prob, nothing, u, resid)[observable]
    value, (du, dprob) = Zygote.withgradient(loss, u, prob)
    @test value == loss(u, prob) == -60.0
    @test du == [-54.0]
    @test dprob.p.tunable == [-12.0]
end

@testset "Symbolic solution indexing agrees with ForwardDiff (#1594)" begin
    @variables x(t)[1:2]
    @parameters p[1:2] = [1.0, 2.0]
    @mtkcompile sys = System(
        [D(x[1]) ~ -p[1] * x[1], D(x[2]) ~ -p[2] * x[2]], t
    )
    prob = ODEProblem(sys, [x => [1.0, 1.0]], (0.0, 1.0))
    set_p = SymbolicIndexingInterface.setp_oop(prob, p)
    sensealg = InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true))
    solve_ode(prob, set_p, ps) = solve(
        remake(prob; p = set_p(prob, ps)), Tsit5();
        saveat = 0.1, reltol = 1.0e-10, abstol = 1.0e-12, sensealg
    )
    ode_loss(f, ps) = f(solve_ode(prob, set_p, ps))

    @mtkcompile dsys = System(
        [0 ~ -p[1] * x[1] - D(x[1]), 0 ~ -p[2] * x[2] - D(x[2])], t
    )
    dprob = DAEProblem(dsys, [x => [1.0, 1.0]], (0.0, 1.0))
    set_dp = SymbolicIndexingInterface.setp_oop(dprob, p)
    dae_loss(f, ps) = f(
        solve(
            remake(dprob; p = set_dp(dprob, ps)), DFBDF();
            saveat = 0.1, reltol = 1.0e-10, abstol = 1.0e-12
        )
    )

    # `y[2]` is eliminated, so `y` is an observed array symbol.
    @variables y(t)[1:2]
    @mtkcompile osys = System([D(y[1]) ~ -p[1] * y[1], 0 ~ y[2] - p[2] * y[1]], t)
    oprob = ODEProblem(osys, [y[1] => 1.0], (0.0, 1.0))
    set_op = SymbolicIndexingInterface.setp_oop(oprob, p)

    losses = (
        ps -> ode_loss(sol -> sum(abs2, reduce(hcat, sol[x])), ps),
        ps -> ode_loss(sol -> sum(abs2, reduce(hcat, sol[x[1]])), ps),
        ps -> ode_loss(sol -> sum(abs2, sol[x][end]), ps),
        ps -> sum(abs2, solve_ode(oprob, set_op, ps)[y][end]),
        ps -> dae_loss(sol -> sum(abs2, reduce(hcat, sol[x])), ps),
        ps -> dae_loss(sol -> sum(abs2, sol[x[2]]), ps),
        ps -> dae_loss(sol -> sum(abs2, reduce(hcat, [sol[x[1]], sol[x[2]]])), ps),
        ps -> dae_loss(sol -> sum(abs2, sol[x][end]), ps),
    )
    for loss in losses
        @test Zygote.gradient(loss, [1.0, 2.0])[1] ≈ ForwardDiff.gradient(loss, [1.0, 2.0])
    end
end

# Non-symbolic indices on DAE/RODE solutions must keep the generic `AbstractArray`
# rules: a correct gradient, or an error, never a different answer.
@testset "Non-symbolic indexing of DAE/RODE solutions under AD" begin
    f(u, p, t) = -p .* u
    fd(du, u, p, t) = du .+ p .* u
    dprob = DAEProblem(
        fd, -[1.0, 4.0], [1.0, 2.0], (0.0, 1.0), [1.0, 2.0];
        differential_vars = [true, true]
    )
    dsol = solve(dprob, DFBDF(); saveat = 0.25)
    g(u, p, t) = 0.1 .* u
    sprob = SDEProblem(f, g, [1.0, 2.0], (0.0, 1.0), [1.0, 2.0])
    ssol = solve(sprob, SOSRI(); saveat = 0.25, seed = 1)

    idxs = (
        (3,), (10,), (CartesianIndex(2, 3),), (1:2,), ([1, 3],), (2:2:4,),
        (trues(10),), (:,), (:, 2), (1, 2), (1:2, 3), (1, :),
    )
    loss(idx) = s -> sum(abs2, Array(s[idx...]))
    ones_like(y::Number) = 1.0
    ones_like(y) = ones(size(y))
    grad_matrix(sol, g::AbstractMatrix) = Array(g)
    grad_matrix(sol, g::AbstractVector{<:AbstractVector}) = reduce(hcat, g)
    grad_matrix(sol, g::NamedTuple) = grad_matrix(sol, g.u)
    # Central differences of `loss` in each saved state value. The losses are
    # quadratic in `sol.u`, so this is exact up to roundoff.
    function fd_grad(loss, sol; h = 1.0e-4)
        G = zeros(size(Array(sol)))
        for j in eachindex(sol.u), k in eachindex(sol.u[j])
            sp, sm = deepcopy(sol), deepcopy(sol)
            sp.u[j][k] += h
            sm.u[j][k] -= h
            G[k, j] = (loss(sp) - loss(sm)) / 2h
        end
        return G
    end
    function outcome(thunk)
        return try
            thunk()
        catch e
            e
        end
    end

    for sol in (dsol, ssol), idx in idxs
        @test sol isa SciMLBase.AbstractODESolution && !(sol isa ODESolution)

        # ChainRules: the rule applied is exactly the generic `AbstractArray` one.
        generic = outcome(
            () -> invoke(
                ChainRulesCore.rrule,
                Tuple{typeof(getindex), AbstractArray, map(typeof, idx)...},
                getindex, sol, idx...
            )
        )
        rule = outcome(() -> ChainRulesCore.rrule(getindex, sol, idx...))
        if generic isa Exception
            @test typeof(rule) == typeof(generic)
        else
            @test rule[1] == generic[1]
            dgeneric = outcome(() -> ChainRulesCore.unthunk.(generic[2](ones_like(generic[1]))))
            drule = outcome(() -> ChainRulesCore.unthunk.(rule[2](ones_like(rule[1]))))
            if dgeneric isa Exception
                @test typeof(drule) == typeof(dgeneric)
            else
                @test drule == dgeneric
            end
        end

        # Zygote: the gradient is the true derivative of the loss, or an error.
        l = loss(idx)
        primal = outcome(() -> l(sol))
        zg = outcome(() -> Zygote.gradient(l, sol)[1])
        if primal isa Exception
            @test zg isa Exception
        elseif !(zg isa Exception)
            @test grad_matrix(sol, zg) ≈ fd_grad(l, sol) atol = 1.0e-6
        end
    end
end

# A reordered `save_idxs` stores the states in a different column order, so a
# symbolic read must scatter its cotangent to the column it read from.
@testset "Reverse-mode symbolic indexing of reordered saved states" begin
    @variables x(t) y(t) z(t) w(t)
    @mtkcompile sys = System(
        [D(x) ~ -x, D(y) ~ -2y, D(z) ~ -3z, w ~ x + 2y + 4z], t
    )
    prob = ODEProblem(sys, [x => 1.0, y => 2.0, z => 3.0], (0.0, 1.0))
    saved = [sys.z, sys.x, sys.y]
    sol = solve(prob, Tsit5(); saveat = [0.0, 0.5, 1.0], save_idxs = saved)
    @test sol[sys.x] == map(u -> u[2], sol.u)

    rebuild(sol, u) = SciMLBase.build_solution(
        sol.prob, sol.alg, sol.t, u; saved_subsystem = sol.saved_subsystem
    )
    function raw_fd(f, sol)
        h = 1.0e-6
        return map(eachindex(sol.u)) do k
            map(eachindex(sol.u[k])) do j
                up = map(copy, sol.u)
                up[k][j] += h
                um = map(copy, sol.u)
                um[k][j] -= h
                (f(rebuild(sol, up)) - f(rebuild(sol, um))) / 2h
            end
        end
    end
    sumsq(r) = sum(abs2, reduce(vcat, r))

    losses = (
        sol -> sumsq(sol[sys.x]),
        sol -> sumsq(sol[sys.z]),
        sol -> sumsq(sol[sys.w]),
        sol -> sumsq(sol[[sys.x, sys.y]]),
        sol -> sumsq(sol[[sys.z, sys.x]]),
        sol -> sumsq(sol[[sys.w, sys.y]]),
    )
    @testset "loss $n" for (n, loss) in enumerate(losses)
        expected = raw_fd(loss, sol)
        zg = Zygote.gradient(loss, sol)[1]
        @test zg.u ≈ expected atol = 1.0e-5
        mc = DifferentiationInterface.gradient(loss, AutoMooncake(), sol)
        @test hasproperty(mc, :fields)
        @test mc.fields.u ≈ expected atol = 1.0e-5
    end

    # `rrule`s for a scalar symbol.
    for (args, loss) in (
            ((sys.x,), sol -> sumsq(sol[sys.x])),
            ((sys.z,), sol -> sumsq(sol[sys.z])),
        )
        y, pullback = ChainRulesCore.rrule(getindex, sol, args...)
        du = pullback(2 .* y)[2]
        @test du ≈ raw_fd(loss, sol) atol = 1.0e-5
    end
end

@testset "Reverse-mode time-indexed symbolic read of reordered saved states" begin
    sys = SymbolicIndexingInterface.SymbolCache([:x, :y, :z], [], :t)
    prob = ODEProblem(ODEFunction((u, p, t) -> -u; sys), [1.0, 2.0, 3.0], (0.0, 1.0))
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:z, :y, :x])
    u = [[3.0, 2.0, 1.0], [6.0, 5.0, 4.0]]
    sol = SciMLBase.build_solution(prob, :NoAlgorithm, [0.0, 1.0], u; saved_subsystem = ss)
    @test sol[:x, 2] == 4.0
    @test Zygote.gradient(sol -> sol[:x, 2]^2, sol)[1].u == [zeros(3), [0.0, 0.0, 8.0]]
    @test Zygote.gradient(sol -> sol[:z, 1]^2, sol)[1].u == [[6.0, 0.0, 0.0], zeros(3)]
end
