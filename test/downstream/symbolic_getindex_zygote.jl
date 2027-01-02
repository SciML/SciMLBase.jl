using ModelingToolkit, OrdinaryDiffEq, SymbolicIndexingInterface, Test, ForwardDiff, SciMLBase
using ModelingToolkit: t_nounits as t, D_nounits as D
using OrdinaryDiffEqBDF: DFBDF
using SciMLSensitivity: InterpolatingAdjoint, ReverseDiffVJP
using StochasticDiffEq: SOSRI
using ChainRulesCore: ChainRulesCore
using Zygote: Zygote
using RecursiveArrayTools: ArrayPartition, DiffEqArray
using SymbolicIndexingInterface: SymbolCache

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

struct _SlotZygoteSys end
SymbolicIndexingInterface.symbolic_container(::_SlotZygoteSys) =
    SymbolicIndexingInterface.SymbolCache([:x, :y], [:p], :t)
SymbolicIndexingInterface.is_observed(::_SlotZygoteSys, sym) = sym in (:obs, :ctrl, :ponly, :uonly)
function Base.getproperty(::_SlotZygoteSys, sym::Symbol)
    sym in (:obs, :ctrl, :ponly, :uonly) && return :(p * x)
    throw(ArgumentError("Unknown observation $sym"))
end
SymbolicIndexingInterface.get_all_timeseries_indexes(::_SlotZygoteSys, sym) =
    Set([SymbolicIndexingInterface.ContinuousTimeseries()])

struct _SlotZygoteSys3 end
SymbolicIndexingInterface.symbolic_container(::_SlotZygoteSys3) =
    SymbolicIndexingInterface.SymbolCache([:x, :y, :z], [:p], :t)
SymbolicIndexingInterface.is_observed(::_SlotZygoteSys3, sym) = sym === :obs
function Base.getproperty(::_SlotZygoteSys3, sym::Symbol)
    sym === :obs && return :(p * x)
    throw(ArgumentError("Unknown observation $sym"))
end
SymbolicIndexingInterface.get_all_timeseries_indexes(::_SlotZygoteSys3, sym) =
    Set([SymbolicIndexingInterface.ContinuousTimeseries()])

@testset "Projected saved_slot observed gradients" begin
    seen_sc = Any[]
    function slot_obs(sym, u, p, t)
        c = SciMLBase.saved_slot(u) == 2 ? 3.0 : 2.0
        if u isa SciMLBase.SavedStateView
            ChainRulesCore.ignore_derivatives() do
                push!(seen_sc, SymbolicIndexingInterface.symbolic_container(u))
            end
        end
        return c * p[1] * u[1]
    end
    fn = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _SlotZygoteSys(), observed = slot_obs)
    prob = ODEProblem(fn, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:x])
    sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss)

    # Slot-dependent callback: primal 105, analytic & ForwardDiff (∂u2=21, ∂p=15)
    empty!(seen_sc)
    du_fd = ForwardDiff.gradient(
        u2 -> begin
            sp = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [oftype(u2, [2.0]), u2]; saved_subsystem = ss)
            sp[:obs, 2]
        end, [5.0]
    )
    dp_fd = ForwardDiff.gradient(
        pv -> begin
            pp = remake(prob; p = pv)
            sp = SciMLBase.build_solution(pp, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss)
            sp[:obs, 2]
        end, [7.0]
    )
    @test du_fd == [21.0]
    @test dp_fd == [15.0]
    empty!(seen_sc)
    zg = Zygote.withgradient(s -> s[:obs, 2], sol)
    @test zg.val == 105.0
    @test zg.grad[1].u == [[0.0], [21.0]]
    @test zg.grad[1].prob.p == [15.0]
    @test !isempty(seen_sc) && all(s -> s === sol, seen_sc)

    # Slot-independent control
    fn_ctrl = ODEFunction(
        (u, p, t) -> [0.0, 0.0]; sys = _SlotZygoteSys(),
        observed = (sym, u, p, t) -> 2.0 * p[1] * u[1],
    )
    prob_ctrl = ODEProblem(fn_ctrl, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss_ctrl = SciMLBase.get_save_idxs_and_saved_subsystem(prob_ctrl, [:x])
    sol_ctrl = SciMLBase.build_solution(
        prob_ctrl, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_ctrl
    )
    zg_ctrl = Zygote.withgradient(s -> s[:ctrl, 2], sol_ctrl)
    @test zg_ctrl.val == 70.0
    @test zg_ctrl.grad[1].u == [[0.0], [14.0]]
    @test zg_ctrl.grad[1].prob.p == [10.0]

    # Parameter-only and state-only observed (zero cotangent on inactive input)
    fn_p = ODEFunction(
        (u, p, t) -> [0.0, 0.0]; sys = _SlotZygoteSys(),
        observed = (sym, u, p, t) -> (SciMLBase.saved_slot(u) == 2 ? 3.0 : 2.0) * p[1],
    )
    prob_p = ODEProblem(fn_p, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss_p = SciMLBase.get_save_idxs_and_saved_subsystem(prob_p, [:x])
    sol_p = SciMLBase.build_solution(
        prob_p, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_p
    )
    zg_p = Zygote.withgradient(s -> s[:ponly, 2], sol_p)
    @test zg_p.val == 21.0
    @test zg_p.grad[1].u == [[0.0], [0.0]]
    @test zg_p.grad[1].prob.p == [3.0]

    fn_u = ODEFunction(
        (u, p, t) -> [0.0, 0.0]; sys = _SlotZygoteSys(),
        observed = (sym, u, p, t) -> (SciMLBase.saved_slot(u) == 2 ? 3.0 : 2.0) * u[1],
    )
    prob_u = ODEProblem(fn_u, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss_u = SciMLBase.get_save_idxs_and_saved_subsystem(prob_u, [:x])
    sol_u = SciMLBase.build_solution(
        prob_u, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_u
    )
    zg_u = Zygote.withgradient(s -> s[:uonly, 2], sol_u)
    @test zg_u.val == 15.0
    @test zg_u.grad[1].u == [[0.0], [3.0]]
    @test zg_u.grad[1].prob.p == [0.0]

    # Partial non-first state (save_idxs = [:y], callback reads u[2])
    fn_y = ODEFunction(
        (u, p, t) -> [0.0, 0.0]; sys = _SlotZygoteSys(),
        observed = (sym, u, p, t) -> (SciMLBase.saved_slot(u) == 2 ? 3.0 : 2.0) * p[1] * u[2],
    )
    prob_y = ODEProblem(fn_y, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss_y = SciMLBase.get_save_idxs_and_saved_subsystem(prob_y, [:y])
    sol_y = SciMLBase.build_solution(
        prob_y, nothing, [0.0, 1.0], [[9.0], [5.0]]; saved_subsystem = ss_y
    )
    zg_y = Zygote.withgradient(s -> s[:obs, 2], sol_y)
    @test zg_y.val == 105.0
    @test zg_y.grad[1].u == [[0.0], [21.0]]
    @test zg_y.grad[1].prob.p == [15.0]

    # Full reordered states (save_idxs = [2, 1]; saved u is [y, x])
    ss_reordered = SciMLBase.SavedSubsystem(prob, prob.p, [2, 1])
    sol_reordered = SciMLBase.build_solution(
        prob, nothing, [0.0, 1.0], [[9.0, 2.0], [4.0, 5.0]]; saved_subsystem = ss_reordered
    )
    zg_reordered = Zygote.withgradient(s -> s[:obs, 2], sol_reordered)
    @test zg_reordered.val == 70.0
    @test zg_reordered.grad[1].u == [[0.0, 0.0], [0.0, 14.0]]
    @test zg_reordered.grad[1].prob.p == [10.0]

    # Partial reordered states (save_idxs = [:z, :x] of [:x, :y, :z]; saved u is [z, x])
    fn_3 = ODEFunction(
        (u, p, t) -> [0.0, 0.0, 0.0]; sys = _SlotZygoteSys3(),
        observed = (sym, u, p, t) -> (SciMLBase.saved_slot(u) == 2 ? 3.0 : 2.0) * p[1] * (u[1] + 2u[3]),
    )
    prob_3 = ODEProblem(fn_3, [2.0, 9.0, 3.0], (0.0, 1.0), [7.0])
    _, ss_3 = SciMLBase.get_save_idxs_and_saved_subsystem(prob_3, [:z, :x])
    sol_3 = SciMLBase.build_solution(
        prob_3, nothing, [0.0, 1.0], [[3.0, 2.0], [4.0, 5.0]]; saved_subsystem = ss_3
    )
    # x = 5, z = 4, c = 3, p = 7 => 3 * 7 * (5 + 8) = 273; ∂z = 42, ∂x = 21, ∂p = 39
    zg_3 = Zygote.withgradient(s -> s[:obs, 2], sol_3)
    @test zg_3.val == 273.0
    @test zg_3.grad[1].u == [[0.0, 0.0], [42.0, 21.0]]
    @test zg_3.grad[1].prob.p == [39.0]

    # Scalar saved state
    ss_sc = SciMLBase.SavedSubsystem(prob, prob.p, 1)
    sol_sc = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_sc)
    zg_sc = Zygote.withgradient(s -> s[:obs, 2], sol_sc)
    @test zg_sc.val == 105.0
    @test zg_sc.grad[1].u == [0.0, 21.0]
    @test zg_sc.grad[1].prob.p == [15.0]

    # Mixed symbolic, numeric, array, and structural cotangent accumulation
    # keeps state and parameter contributions instead of broadcasting the
    # array-shaped solution cotangents and dropping `prob.p`.
    zg_mixed_numeric = Zygote.withgradient(s -> s[:obs, 2] + s[1, 2], sol)
    @test zg_mixed_numeric.val == 110.0
    @test zg_mixed_numeric.grad[1].u == [[0.0], [22.0]]
    @test zg_mixed_numeric.grad[1].prob.p == [15.0]

    zg_mixed_storage = Zygote.withgradient(s -> s[:obs, 2] + sum(s.u[2]), sol)
    @test zg_mixed_storage.val == 110.0
    @test zg_mixed_storage.grad[1].u == [[0.0], [22.0]]
    @test zg_mixed_storage.grad[1].prob.p == [15.0]

    zg_mixed_parameter = Zygote.withgradient(s -> s[:obs, 2] + s.prob.p[1], sol)
    @test zg_mixed_parameter.val == 112.0
    @test zg_mixed_parameter.grad[1].u == [[0.0], [21.0]]
    @test zg_mixed_parameter.grad[1].prob.p == [16.0]

    zg_mixed_series = Zygote.withgradient(s -> s[:obs, 2] + sum(s[:x]), sol)
    @test zg_mixed_series.val == 112.0
    @test zg_mixed_series.grad[1].u == [[1.0], [22.0]]
    @test zg_mixed_series.grad[1].prob.p == [15.0]

    # N-ary addition reaches `Zygote.accum` with more than two cotangents at
    # once; these must not fall through to array broadcasting and drop `prob.p`.
    zg_mixed_nary = Zygote.withgradient(s -> s[:obs, 2] + s[1, 2] + sum(s[:x]), sol)
    @test zg_mixed_nary.val == 117.0
    @test zg_mixed_nary.grad[1].u == [[1.0], [23.0]]
    @test zg_mixed_nary.grad[1].prob.p == [15.0]

    zg_mixed_nary_storage = Zygote.withgradient(
        s -> s[:obs, 2] + s[1, 2] + sum(s[:x]) + sum(s.u[2]), sol
    )
    @test zg_mixed_nary_storage.val == 122.0
    @test zg_mixed_nary_storage.grad[1].u == [[1.0], [24.0]]
    @test zg_mixed_nary_storage.grad[1].prob.p == [15.0]

    # Omitted saved state throws ArgumentError in primal/pullback
    fn_omit = ODEFunction(
        (u, p, t) -> [0.0, 0.0]; sys = _SlotZygoteSys(),
        observed = (sym, u, p, t) -> p[1] * u[2],
    )
    prob_omit = ODEProblem(fn_omit, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss_omit = SciMLBase.get_save_idxs_and_saved_subsystem(prob_omit, [:x])
    sol_omit = SciMLBase.build_solution(
        prob_omit, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_omit
    )
    @test_throws ArgumentError Zygote.withgradient(s -> s[:obs, 2], sol_omit)
end

const _UNPROJ_EXPR_PONLY = :(2 * p)
const _UNPROJ_EXPR_STATE = :(2 * p * x)

struct _ResolvedObsSys end
SymbolicIndexingInterface.symbolic_container(::_ResolvedObsSys) =
    SymbolicIndexingInterface.SymbolCache([:x, :y], [:p], :t)
SymbolicIndexingInterface.is_observed(::_ResolvedObsSys, sym) =
    sym === :ponly || sym === :state_dep || sym == _UNPROJ_EXPR_PONLY || sym == _UNPROJ_EXPR_STATE
function Base.getproperty(::_ResolvedObsSys, sym::Symbol)
    sym === :ponly && return _UNPROJ_EXPR_PONLY
    sym === :state_dep && return _UNPROJ_EXPR_STATE
    throw(ArgumentError("Unknown observation $sym"))
end
SymbolicIndexingInterface.get_all_timeseries_indexes(::_ResolvedObsSys, sym) =
    Set([SymbolicIndexingInterface.ContinuousTimeseries()])

@testset "Unprojected resolved-symbol observed gradients" begin
    # Evaluate resolved expressions only; an unresolved raw Symbol takes a
    # distinct wrong-sign branch so bypassing SII.observed fails visibly.
    function eval_obs(sym, u, p, t)
        if sym == _UNPROJ_EXPR_PONLY
            return 2.0 * p[1]
        elseif sym == _UNPROJ_EXPR_STATE
            return 2.0 * p[1] * u[1]
        else
            return -5.0 * p[1] * u[1]
        end
    end
    fn = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _ResolvedObsSys(), observed = eval_obs)
    prob = ODEProblem(fn, [2.0, 9.0], (0.0, 1.0), [7.0])
    sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [[2.0, 9.0], [5.0, 4.0]])

    # Unprojected parameter-only observed (symbol and direct Expr)
    for (q, du_exp, dp_exp, val_exp) in (
            (:ponly, [0.0, 0.0], [2.0], 14.0),
            (_UNPROJ_EXPR_PONLY, [0.0, 0.0], [2.0], 14.0),
            (:state_dep, [14.0, 0.0], [10.0], 70.0),
            (_UNPROJ_EXPR_STATE, [14.0, 0.0], [10.0], 70.0),
        )
        du_fd = ForwardDiff.gradient(
            u2 -> SciMLBase.build_solution(
                prob, nothing, [0.0, 1.0], [oftype(u2, [2.0, 9.0]), u2]
            )[q, 2],
            [5.0, 4.0]
        )
        dp_fd = ForwardDiff.gradient(
            pv -> SciMLBase.build_solution(
                remake(prob; p = pv), nothing, [0.0, 1.0], [[2.0, 9.0], [5.0, 4.0]]
            )[q, 2],
            [7.0]
        )
        @test du_fd == du_exp
        @test dp_fd == dp_exp
        zg = Zygote.withgradient(s -> s[q, 2], sol)
        @test zg.val == val_exp
        @test zg.grad[1].u == [[0.0, 0.0], du_exp]
        @test zg.grad[1].prob.p == dp_exp
    end

    # Projected controls (symbol and direct Expr)
    _, ss_proj = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:x])
    sol_proj = SciMLBase.build_solution(
        prob, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_proj
    )
    zg_pp = Zygote.withgradient(s -> s[:ponly, 2], sol_proj)
    @test zg_pp.val == 14.0
    @test zg_pp.grad[1].u == [[0.0], [0.0]]
    @test zg_pp.grad[1].prob.p == [2.0]
    zg_pe = Zygote.withgradient(s -> s[_UNPROJ_EXPR_PONLY, 2], sol_proj)
    @test zg_pe.val == 14.0
    @test zg_pe.grad[1].u == [[0.0], [0.0]]
    @test zg_pe.grad[1].prob.p == [2.0]
    zg_ps = Zygote.withgradient(s -> s[:state_dep, 2], sol_proj)
    @test zg_ps.val == 70.0
    @test zg_ps.grad[1].u == [[0.0], [14.0]]
    @test zg_ps.grad[1].prob.p == [10.0]
    zg_pes = Zygote.withgradient(s -> s[_UNPROJ_EXPR_STATE, 2], sol_proj)
    @test zg_pes.val == 70.0
    @test zg_pes.grad[1].u == [[0.0], [14.0]]
    @test zg_pes.grad[1].prob.p == [10.0]

    # Full-reordered SavedSubsystem control
    ss_fr = SciMLBase.SavedSubsystem(prob, prob.p, [2, 1])
    sol_fr = SciMLBase.build_solution(
        prob, nothing, [0.0, 1.0], [[9.0, 2.0], [4.0, 5.0]]; saved_subsystem = ss_fr
    )
    zg_frp = Zygote.withgradient(s -> s[:ponly, 2], sol_fr)
    @test zg_frp.val == 14.0
    @test zg_frp.grad[1].u == [[0.0, 0.0], [0.0, 0.0]]
    @test zg_frp.grad[1].prob.p == [2.0]
    zg_frs = Zygote.withgradient(s -> s[:state_dep, 2], sol_fr)
    @test zg_frs.val == 70.0
    @test zg_frs.grad[1].u == [[0.0, 0.0], [0.0, 14.0]]
    @test zg_frs.grad[1].prob.p == [10.0]

    # DespecializedParameters control on unprojected resolved-symbol pullback
    dprob = ODEProblem(fn, [2.0, 9.0], (0.0, 1.0), SciMLBase.DespecializedParameters([7.0]))
    dsol = SciMLBase.build_solution(dprob, nothing, [0.0, 1.0], [[2.0, 9.0], [5.0, 4.0]])
    zg_dp = Zygote.withgradient(s -> s[:ponly, 2], dsol)
    @test zg_dp.val == 14.0
    @test zg_dp.grad[1].u == [[0.0, 0.0], [0.0, 0.0]]
    @test zg_dp.grad[1].prob.p == (params = [2.0],)
    zg_ds = Zygote.withgradient(s -> s[:state_dep, 2], dsol)
    @test zg_ds.val == 70.0
    @test zg_ds.grad[1].u == [[0.0, 0.0], [14.0, 0.0]]
    @test zg_ds.grad[1].prob.p == (params = [10.0],)

    fn_np = ODEFunction(
        (u, p, t) -> [0.0, 0.0]; sys = _ResolvedObsSys(),
        observed = (sym, u, p, t) -> 4.0 * u[1],
    )
    prob_np = ODEProblem(fn_np, [2.0, 9.0], (0.0, 1.0), "constant")
    sol_np = SciMLBase.build_solution(prob_np, nothing, [0.0, 1.0], [[2.0, 9.0], [5.0, 4.0]])
    zg_np = Zygote.withgradient(s -> s[:state_dep, 2], sol_np)
    @test zg_np.val == 20.0
    @test zg_np.grad[1].u == [[0.0, 0.0], [4.0, 0.0]]
    @test zg_np.grad[1].prob.p isa ChainRulesCore.NoTangent

    # Non-observed state and integer indexing controls (is_observed == false)
    @test !SymbolicIndexingInterface.is_observed(sol, :x)
    zg_st = Zygote.withgradient(s -> s[:x, 2], sol)
    @test zg_st.val == 5.0
    @test zg_st.grad[1].u == [[0.0, 0.0], [1.0, 0.0]]
    @test zg_st.grad[1].prob.p == [0.0]
    zg_int = Zygote.withgradient(s -> s[1, 2], sol)
    @test zg_int.val == 5.0
    @test zg_int.grad[1].u == [[0.0, 0.0], [1.0, 0.0]]
    @test zg_int.grad[1].prob.p == [0.0]
end

struct _OriginObsSys end
SymbolicIndexingInterface.symbolic_container(::_OriginObsSys) =
    SymbolicIndexingInterface.SymbolCache([:x, :y], [:p], :t)
SymbolicIndexingInterface.is_observed(::_OriginObsSys, sym) = sym === :obs
Base.getproperty(::_OriginObsSys, sym::Symbol) =
    sym === :obs ? :(p * x) : throw(ArgumentError("Unknown observation $sym"))
SymbolicIndexingInterface.get_all_timeseries_indexes(::_OriginObsSys, sym) =
    Set([SymbolicIndexingInterface.ContinuousTimeseries()])

struct _OriginObsSys3 end
SymbolicIndexingInterface.symbolic_container(::_OriginObsSys3) =
    SymbolicIndexingInterface.SymbolCache([:x, :y, :z], [:p], :t)
SymbolicIndexingInterface.is_observed(::_OriginObsSys3, sym) = sym === :obs
Base.getproperty(::_OriginObsSys3, sym::Symbol) =
    sym === :obs ? :(p * x) : throw(ArgumentError("Unknown observation $sym"))
SymbolicIndexingInterface.get_all_timeseries_indexes(::_OriginObsSys3, sym) =
    Set([SymbolicIndexingInterface.ContinuousTimeseries()])

@testset "Projected originating-solution cotangents and single-eval stateful callbacks" begin
    # Scalar save_idxs = 1 reading from the originating solution
    function from_origin(sym, u, p, t)
        if applicable(SymbolicIndexingInterface.symbolic_container, u)
            sol = SymbolicIndexingInterface.symbolic_container(u)
            j = findfirst(==(t), sol.t)
            return p * sol.u[j]
        end
        return p * only(u)
    end
    fn_origin = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = from_origin)
    prob_origin = ODEProblem(fn_origin, [2.0, 9.0], (0.0, 1.0), 7.0)
    ss_origin = SciMLBase.SavedSubsystem(prob_origin, prob_origin.p, 1)
    sol_origin = SciMLBase.build_solution(
        prob_origin, nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_origin
    )
    du2_fd = ForwardDiff.derivative(
        u2 -> SciMLBase.build_solution(
            prob_origin, nothing, [0.0, 1.0], [oftype(u2, 2.0), u2]; saved_subsystem = ss_origin
        )[:obs, 2],
        5.0
    )
    dp_fd = ForwardDiff.derivative(
        pv -> SciMLBase.build_solution(
            remake(prob_origin; p = pv), nothing, [0.0, 1.0], [2.0, 5.0];
            saved_subsystem = ss_origin
        )[:obs, 2],
        7.0
    )
    @test du2_fd == 7.0
    @test dp_fd == 5.0
    zg_origin = Zygote.withgradient(s -> s[:obs, 2], sol_origin)
    @test zg_origin.val == 35.0
    @test zg_origin.grad[1].u == [0.0, 7.0]
    @test zg_origin.grad[1].prob.p == 5.0

    # Direct-state u[1] control on identical scalar-save fixture
    direct_obs(sym, u, p, t) = p * u[1]
    fn_direct = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = direct_obs)
    prob_direct = ODEProblem(fn_direct, [2.0, 9.0], (0.0, 1.0), 7.0)
    ss_direct = SciMLBase.SavedSubsystem(prob_direct, prob_direct.p, 1)
    sol_direct = SciMLBase.build_solution(
        prob_direct, nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_direct
    )
    zg_direct = Zygote.withgradient(s -> s[:obs, 2], sol_direct)
    @test zg_direct.val == 35.0
    @test zg_direct.grad[1].u == [0.0, 7.0]
    @test zg_direct.grad[1].prob.p == 5.0

    function origin_state_values(sym, u, p, t)
        sol = SymbolicIndexingInterface.symbolic_container(u)
        return 3.0 * SymbolicIndexingInterface.state_values(sol, 2)[1]
    end
    fn_osv = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = origin_state_values)
    prob_osv = ODEProblem(fn_osv, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss_osv = SciMLBase.get_save_idxs_and_saved_subsystem(prob_osv, [:x])
    sol_osv = SciMLBase.build_solution(
        prob_osv, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_osv
    )
    zg_osv = Zygote.withgradient(s -> s[:obs, 2], sol_osv)
    @test zg_osv.val == 15.0
    @test zg_osv.grad[1].u == [[0.0], [3.0]]
    @test zg_osv.grad[1].prob.p == [0.0]

    # Reconstructing an omitted state from the originating problem sends its
    # cotangent to `prob.u0` rather than dropping it or copying primal `u0`.
    function origin_unsaved_state(sym, u, p, t)
        sol = SymbolicIndexingInterface.symbolic_container(u)
        return 3.0 * SymbolicIndexingInterface.state_values(sol, 2)[2]
    end
    fn_ous = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = origin_unsaved_state)
    prob_ous = ODEProblem(fn_ous, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss_ous = SciMLBase.get_save_idxs_and_saved_subsystem(prob_ous, [:x])
    sol_ous = SciMLBase.build_solution(
        prob_ous, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_ous
    )
    du0_fd = ForwardDiff.gradient(
        u0v -> SciMLBase.build_solution(
            remake(prob_ous; u0 = u0v), nothing, [0.0, 1.0], [[2.0], [5.0]];
            saved_subsystem = ss_ous
        )[:obs, 2],
        [2.0, 9.0]
    )
    @test du0_fd == [0.0, 3.0]
    zg_ous = Zygote.withgradient(s -> s[:obs, 2], sol_ous)
    @test zg_ous.val == 27.0
    @test zg_ous.grad[1].u == [[0.0], [0.0]]
    @test zg_ous.grad[1].prob.p == [0.0]
    @test zg_ous.grad[1].prob.u0 == [0.0, 3.0]

    zg_ous_mixed = Zygote.withgradient(s -> s[:obs, 2] + s[1, 2], sol_ous)
    @test zg_ous_mixed.val == 32.0
    @test zg_ous_mixed.grad[1].u == [[0.0], [1.0]]
    @test zg_ous_mixed.grad[1].prob.p == [0.0]
    @test zg_ous_mixed.grad[1].prob.u0 == [0.0, 3.0]

    # Different saved slot through originating solution: scalar, vector, partial reordered
    function diff_slot_sc(sym, u, p, t)
        sol = SymbolicIndexingInterface.symbolic_container(u)
        return p * sol.u[1]
    end
    fn_ds = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = diff_slot_sc)
    prob_ds = ODEProblem(fn_ds, [2.0, 9.0], (0.0, 1.0), 7.0)
    ss_ds = SciMLBase.SavedSubsystem(prob_ds, prob_ds.p, 1)
    sol_ds = SciMLBase.build_solution(
        prob_ds, nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_ds
    )
    zg_ds = Zygote.withgradient(s -> s[:obs, 2], sol_ds)
    @test zg_ds.val == 14.0
    @test zg_ds.grad[1].u == [7.0, 0.0]
    @test zg_ds.grad[1].prob.p == 2.0

    function diff_slot_vec(sym, u, p, t)
        sol = SymbolicIndexingInterface.symbolic_container(u)
        return p[1] * sol.u[1][1]
    end
    fn_dv = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = diff_slot_vec)
    prob_dv = ODEProblem(fn_dv, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss_dv = SciMLBase.get_save_idxs_and_saved_subsystem(prob_dv, [:x])
    sol_dv = SciMLBase.build_solution(
        prob_dv, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_dv
    )
    zg_dv = Zygote.withgradient(s -> s[:obs, 2], sol_dv)
    @test zg_dv.val == 14.0
    @test zg_dv.grad[1].u == [[7.0], [0.0]]
    @test zg_dv.grad[1].prob.p == [2.0]

    # Partial reordered [:z, :x]: saved u is [z, x]
    function diff_slot_3(sym, u, p, t)
        sol = SymbolicIndexingInterface.symbolic_container(u)
        return p[1] * (sol.u[1][1] + 2.0 * sol.u[1][2])
    end
    fn_d3 = ODEFunction((u, p, t) -> [0.0, 0.0, 0.0]; sys = _OriginObsSys3(), observed = diff_slot_3)
    prob_d3 = ODEProblem(fn_d3, [2.0, 9.0, 3.0], (0.0, 1.0), [7.0])
    _, ss_d3 = SciMLBase.get_save_idxs_and_saved_subsystem(prob_d3, [:z, :x])
    sol_d3 = SciMLBase.build_solution(
        prob_d3, nothing, [0.0, 1.0], [[3.0, 2.0], [4.0, 5.0]]; saved_subsystem = ss_d3
    )
    zg_d3 = Zygote.withgradient(s -> s[:obs, 2], sol_d3)
    @test zg_d3.val == 49.0
    @test zg_d3.grad[1].u == [[7.0, 14.0], [0.0, 0.0]]
    @test zg_d3.grad[1].prob.p == [7.0]

    # Reading problem parameter via sol.prob.p and parameter_values(sol) (plain + DespecializedParameters)
    for (p_init, p_exp_val, p_fn, du_zero) in (
            (7.0, 3.0, (sym, u, p, t) -> 3.0 * SymbolicIndexingInterface.symbolic_container(u).prob.p, [0.0, 0.0]),
            (7.0, 3.0, (sym, u, p, t) -> 3.0 * parameter_values(SymbolicIndexingInterface.symbolic_container(u)), [0.0, 0.0]),
            ([7.0], [3.0], (sym, u, p, t) -> 3.0 * SymbolicIndexingInterface.symbolic_container(u).prob.p[1], [[0.0], [0.0]]),
            ([7.0], [3.0], (sym, u, p, t) -> 3.0 * parameter_values(SymbolicIndexingInterface.symbolic_container(u))[1], [[0.0], [0.0]]),
            (SciMLBase.DespecializedParameters([7.0]), (params = [3.0],), (sym, u, p, t) -> 3.0 * parameter_values(SymbolicIndexingInterface.symbolic_container(u))[1], [[0.0], [0.0]]),
        )
        fn_p = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = p_fn)
        prob_p = ODEProblem(fn_p, [2.0, 9.0], (0.0, 1.0), p_init)
        if p_init isa Number
            ss_p = SciMLBase.SavedSubsystem(prob_p, prob_p.p, 1)
            sol_p = SciMLBase.build_solution(prob_p, nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_p)
        else
            _, ss_p = SciMLBase.get_save_idxs_and_saved_subsystem(prob_p, [:x])
            sol_p = SciMLBase.build_solution(prob_p, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_p)
        end
        zg_p = Zygote.withgradient(s -> s[:obs, 2], sol_p)
        @test zg_p.val == 21.0
        @test zg_p.grad[1].u == du_zero
        @test zg_p.grad[1].prob.p == p_exp_val
    end

    # Inactive parameter case (state-only read via originating solution)
    fn_uonly = ODEFunction(
        (u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(),
        observed = (sym, u, p, t) -> 4.0 * SymbolicIndexingInterface.symbolic_container(u).u[1],
    )
    prob_uonly = ODEProblem(fn_uonly, [2.0, 9.0], (0.0, 1.0), 7.0)
    ss_uonly = SciMLBase.SavedSubsystem(prob_uonly, prob_uonly.p, 1)
    sol_uonly = SciMLBase.build_solution(
        prob_uonly, nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_uonly
    )
    zg_uonly = Zygote.withgradient(s -> s[:obs, 2], sol_uonly)
    @test zg_uonly.val == 8.0
    @test zg_uonly.grad[1].u == [4.0, 0.0]
    @test zg_uonly.grad[1].prob.p == 0.0

    # Combined view + originating solution: cotangents must add, not overwrite or double-count
    function both_states_sc(sym, u, p, t)
        sol = SymbolicIndexingInterface.symbolic_container(u)
        return p * (2.0 * u[1] + 3.0 * sol.u[2] + 5.0 * sol.u[1])
    end
    fn_bs = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = both_states_sc)
    prob_bs = ODEProblem(fn_bs, [2.0, 9.0], (0.0, 1.0), 7.0)
    ss_bs = SciMLBase.SavedSubsystem(prob_bs, prob_bs.p, 1)
    sol_bs = SciMLBase.build_solution(
        prob_bs, nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_bs
    )
    # 7 * (2*5 + 3*5 + 5*2) = 7 * 35 = 245; du1 = 35, du2 = 35, dp = 35
    bs_u_fd = ForwardDiff.gradient(
        uv -> SciMLBase.build_solution(
            prob_bs, nothing, [0.0, 1.0], uv; saved_subsystem = ss_bs
        )[:obs, 2],
        [2.0, 5.0]
    )
    bs_p_fd = ForwardDiff.derivative(
        pv -> SciMLBase.build_solution(
            remake(prob_bs; p = pv), nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_bs
        )[:obs, 2],
        7.0
    )
    @test bs_u_fd == [35.0, 35.0]
    @test bs_p_fd == 35.0
    zg_bs = Zygote.withgradient(s -> s[:obs, 2], sol_bs)
    @test zg_bs.val == 245.0
    @test zg_bs.grad[1].u == [35.0, 35.0]
    @test zg_bs.grad[1].prob.p == 35.0

    # Combined view + direct p + different slot + sol.prob.p
    function all_sources_sc(sym, u, p, t)
        sol = SymbolicIndexingInterface.symbolic_container(u)
        return 2.0 * p * u[1] + sol.u[1] * sol.prob.p
    end
    fn_as = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = all_sources_sc)
    prob_as = ODEProblem(fn_as, [2.0, 9.0], (0.0, 1.0), 7.0)
    ss_as = SciMLBase.SavedSubsystem(prob_as, prob_as.p, 1)
    sol_as = SciMLBase.build_solution(
        prob_as, nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_as
    )
    # 2*7*5 + 2*7 = 84; du1 = 7, du2 = 14, dp = 10 + 2 = 12
    as_u_fd = ForwardDiff.gradient(
        uv -> SciMLBase.build_solution(
            prob_as, nothing, [0.0, 1.0], uv; saved_subsystem = ss_as
        )[:obs, 2],
        [2.0, 5.0]
    )
    as_p_fd = ForwardDiff.derivative(
        pv -> SciMLBase.build_solution(
            remake(prob_as; p = pv), nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_as
        )[:obs, 2],
        7.0
    )
    @test as_u_fd == [7.0, 14.0]
    @test as_p_fd == 12.0
    zg_as = Zygote.withgradient(s -> s[:obs, 2], sol_as)
    @test zg_as.val == 84.0
    @test zg_as.grad[1].u == [7.0, 14.0]
    @test zg_as.grad[1].prob.p == 12.0

    zg_direct_up = Zygote.withgradient(s -> sum(s.u) + s.prob.p, sol_as)
    @test zg_direct_up.val == 14.0
    @test zg_direct_up.grad[1].u == [1.0, 1.0]
    @test zg_direct_up.grad[1].prob.p == 1.0

    # Combined view + direct p + sol.prob.p (vector and DespecializedParameters)
    function all_sources_vec(sym, u, p, t)
        sol = SymbolicIndexingInterface.symbolic_container(u)
        return 2.0 * p[1] * u[1] + sol.u[1][1] * parameter_values(sol)[1]
    end
    fn_av = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = all_sources_vec)
    for p_init in ([7.0], SciMLBase.DespecializedParameters([7.0]))
        prob_av = ODEProblem(fn_av, [2.0, 9.0], (0.0, 1.0), p_init)
        _, ss_av = SciMLBase.get_save_idxs_and_saved_subsystem(prob_av, [:x])
        sol_av = SciMLBase.build_solution(
            prob_av, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_av
        )
        zg_av = Zygote.withgradient(s -> s[:obs, 2], sol_av)
        p_expected = p_init isa SciMLBase.DespecializedParameters ? (params = [12.0],) : [12.0]
        @test zg_av.val == 84.0
        @test zg_av.grad[1].u == [[7.0], [14.0]]
        @test zg_av.grad[1].prob.p == p_expected
    end

    # A stateful callback executes exactly once for the value and gradient together
    calls = Ref(0)
    seen_sc = Any[]
    function stateful_obs(sym, u, p, t)
        if applicable(SymbolicIndexingInterface.symbolic_container, u)
            g = ChainRulesCore.ignore_derivatives() do
                calls[] += 1
                push!(seen_sc, SymbolicIndexingInterface.symbolic_container(u))
                float(calls[])
            end
            _ = SciMLBase.saved_slot(u)
            return g * (p isa Number ? p : p[1]) * u[1]
        end
        return (p isa Number ? p : p[1]) * only(u)
    end
    fn_st = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = stateful_obs)
    prob_st = ODEProblem(fn_st, [2.0, 9.0], (0.0, 1.0), 7.0)
    ss_st = SciMLBase.SavedSubsystem(prob_st, prob_st.p, 1)
    sol_st = SciMLBase.build_solution(
        prob_st, nothing, [0.0, 1.0], [2.0, 5.0]; saved_subsystem = ss_st
    )
    for _ in 1:2
        calls[] = 0
        empty!(seen_sc)
        zg_st = Zygote.withgradient(s -> s[:obs, 2], sol_st)
        @test calls[] == 1
        @test zg_st.val == 35.0
        @test zg_st.grad[1].u == [0.0, 7.0]
        @test zg_st.grad[1].prob.p == 5.0
        @test length(seen_sc) == 1 && seen_sc[1] === sol_st
    end

    # ForwardDiff single-eval control for stateful callback
    calls[] = 0
    st_fd = ForwardDiff.derivative(
        u2 -> SciMLBase.build_solution(
            prob_st, nothing, [0.0, 1.0], [oftype(u2, 2.0), u2]; saved_subsystem = ss_st
        )[:obs, 2],
        5.0
    )
    @test calls[] == 1
    @test st_fd == 7.0

    # Stateful callback on vector saved state and unprojected solution
    prob_stv = ODEProblem(fn_st, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss_stv = SciMLBase.get_save_idxs_and_saved_subsystem(prob_stv, [:x])
    sol_stv = SciMLBase.build_solution(
        prob_stv, nothing, [0.0, 1.0], [[2.0], [5.0]]; saved_subsystem = ss_stv
    )
    calls[] = 0
    empty!(seen_sc)
    zg_stv = Zygote.withgradient(s -> s[:obs, 2], sol_stv)
    @test calls[] == 1
    @test zg_stv.val == 35.0
    @test zg_stv.grad[1].u == [[0.0], [7.0]]
    @test zg_stv.grad[1].prob.p == [5.0]
    @test length(seen_sc) == 1 && seen_sc[1] === sol_stv

    # Unprojected stateful callback (runs once)
    u_calls = Ref(0)
    function stateful_unproj(sym, u, p, t)
        g = ChainRulesCore.ignore_derivatives() do
            u_calls[] += 1
            float(u_calls[])
        end
        return g * p[1] * u[1]
    end
    fn_stu = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _OriginObsSys(), observed = stateful_unproj)
    prob_stu = ODEProblem(fn_stu, [2.0, 9.0], (0.0, 1.0), [7.0])
    sol_stu = SciMLBase.build_solution(prob_stu, nothing, [0.0, 1.0], [[2.0, 9.0], [5.0, 4.0]])
    u_calls[] = 0
    zg_stu = Zygote.withgradient(s -> s[:obs, 2], sol_stu)
    @test u_calls[] == 1
    @test zg_stu.val == 35.0
    @test zg_stu.grad[1].u == [[0.0, 0.0], [7.0, 0.0]]
    @test zg_stu.grad[1].prob.p == [5.0]

    # Independent variable control on projected solution
    zg_t = Zygote.withgradient(s -> s[:t, 2], sol_stv)
    @test zg_t.val == 1.0
    @test zg_t.grad[1].u == [[0.0], [0.0]]
    @test zg_t.grad[1].prob.p == [0.0]

    # Large-history single-slot forward path executes callback exactly once
    n_big = 2000
    sol_big = SciMLBase.build_solution(
        prob_stv, nothing, collect(range(0.0, 1.0; length = n_big)),
        [[Float64(k)] for k in 1:n_big]; saved_subsystem = ss_stv
    )
    calls[] = 0
    zg_big = Zygote.withgradient(s -> s[:obs, 2], sol_big)
    @test calls[] == 1
    @test zg_big.val == 14.0
    @test zg_big.grad[1].u[2] == [7.0]
    @test zg_big.grad[1].u[1] == [0.0]
    @test zg_big.grad[1].u[end] == [0.0]
    @test zg_big.grad[1].prob.p == [2.0]
end

struct DiscreteADSystem end
SymbolicIndexingInterface.symbolic_container(::DiscreteADSystem) =
    SymbolicIndexingInterface.SymbolCache(
    [:x, :y], [:d], :t;
    timeseries_parameters = Dict(:d => SymbolicIndexingInterface.ParameterTimeseriesIndex(1, 1))
)
SymbolicIndexingInterface.is_observed(::DiscreteADSystem, sym) = sym in (:xyd, :xd)
Base.getproperty(::DiscreteADSystem, sym::Symbol) =
if sym === :xyd
    :(x + y + d)
elseif sym === :xd
    :(x + d)
else
    throw(ArgumentError("Unknown observation $sym"))
end
function SymbolicIndexingInterface.get_all_timeseries_indexes(::DiscreteADSystem, sym::Symbol)
    sym === :d && return Set([1])
    sym in (:xyd, :xd) && return Set([SymbolicIndexingInterface.ContinuousTimeseries(), 1])
    return Set([SymbolicIndexingInterface.ContinuousTimeseries()])
end
function SciMLBase.create_parameter_timeseries_collection(::DiscreteADSystem, p, tspan)
    collection = (
        DiffEqArray([Float64[p[1]]], [Float64(first(tspan))]),
    )
    return SymbolicIndexingInterface.ParameterTimeseriesCollection(collection, copy(p))
end
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::DiscreteADSystem, params::Vector{Float64}, update::Pair
    )
    value = only(last(update))
    return map(i -> i == 1 ? value : params[i], eachindex(params))
end

xyd_observed(sym, u, p, t) = u[1] + u[2] + p[1]
xd_observed(sym, u, p, t) = u[1] + p[1]

function discrete_ad_solution(save_idxs, observed)
    fn = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = DiscreteADSystem(), observed)
    prob = ODEProblem(fn, [2.0, 9.0], (0.0, 1.0), [10.0])
    state_idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, save_idxs)
    us = length(state_idxs) == 1 ? [[2.0], [5.0]] : [[2.0, 9.0], [5.0, 4.0]]
    sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], us; saved_subsystem = ss)
    SciMLBase.save_discretes!(sol, 1.0, [20.0], 1)
    return sol
end

struct DelayADSystem end
SymbolicIndexingInterface.symbolic_container(::DelayADSystem) =
    SymbolicIndexingInterface.SymbolCache([:x, :y], [:p], :t)
SymbolicIndexingInterface.is_markovian(::DelayADSystem) = false
SymbolicIndexingInterface.is_observed(::DelayADSystem, sym) = sym === :obs
Base.getproperty(::DelayADSystem, sym::Symbol) =
    sym === :obs ? :(x + 0.0) : throw(ArgumentError("Unknown observation $sym"))
SymbolicIndexingInterface.get_all_timeseries_indexes(::DelayADSystem, sym) =
    Set([SymbolicIndexingInterface.ContinuousTimeseries()])

delay_observed(sym, u, p, t) = u[1] + 4.0
delay_observed(sym, u, h, p, t) = u[1] + 6.0

@testset "Reverse-mode indexing preserves saved parameter, history, and aggregate context" begin
    full = discrete_ad_solution([:x, :y, :d], xyd_observed)
    @test full[:xyd, 2] == 29.0
    zg_full = Zygote.withgradient(s -> abs2(s[:xyd, 2]), full)
    @test zg_full.val == 841.0
    @test zg_full.grad[1].u == [[0.0, 0.0], [58.0, 58.0]]
    @test zg_full.grad[1].prob.p == [0.0]

    compact = discrete_ad_solution([:x, :d], xd_observed)
    @test compact[:xd, 2] == 25.0
    zg_compact = Zygote.withgradient(s -> abs2(s[:xd, 2]), compact)
    @test zg_compact.val == 625.0
    @test zg_compact.grad[1].u == [[0.0], [50.0]]
    @test zg_compact.grad[1].prob.p == [0.0]

    fn_delay = ODEFunction(
        (u, p, t) -> [0.0, 0.0]; sys = DelayADSystem(), observed = delay_observed
    )
    prob_delay = ODEProblem(fn_delay, [2.0, 9.0], (0.0, 1.0), 7.0)
    _, ss_delay = SciMLBase.get_save_idxs_and_saved_subsystem(prob_delay, [:x])
    ts_delay = [0.0, 1.0]
    us_delay = [[2.0], [5.0]]
    sol_delay = SciMLBase.build_solution(
        prob_delay, nothing, ts_delay, us_delay;
        saved_subsystem = ss_delay, interp = SciMLBase.LinearInterpolation(ts_delay, us_delay)
    )
    @test sol_delay[:obs, 2] == 11.0
    zg_delay = Zygote.withgradient(s -> s[:obs, 2], sol_delay)
    @test zg_delay.val == 11.0
    @test zg_delay.grad[1].u[2][1] == 1.0

    aggregate = SciMLBase.build_solution(
        ODEProblem(
            ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _SlotZygoteSys()),
            [2.0, 9.0], (0.0, 1.0), 7.0
        ),
        nothing, [0.0, 1.0], [[2.0, 9.0], [5.0, 4.0]]
    )
    @test aggregate[(:x, :y), 2] == (5.0, 4.0)
    @test aggregate[[:x, :y], 2] == [5.0, 4.0]
    tuple_loss = s -> s[(:x, :y), 2][1]
    zg_tuple = Zygote.withgradient(tuple_loss, aggregate)
    @test zg_tuple.val == 5.0
    @test zg_tuple.grad[1].u == [[0.0, 0.0], [1.0, 0.0]]
    vector_loss = s -> sum(s[[:x, :y], 2])
    zg_vector = Zygote.withgradient(vector_loss, aggregate)
    @test zg_vector.val == 9.0
    @test zg_vector.grad[1].u == [[0.0, 0.0], [1.0, 1.0]]
    @test_throws ErrorException Zygote.withgradient(s -> s[:unknown, 2], aggregate)
end

@testset "Numeric selectors differentiate saved storage order" begin
    fn = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _SlotZygoteSys())
    prob = ODEProblem(fn, [2.0, 9.0], (0.0, 1.0), [7.0])

    _, ss_y = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:y])
    sol_y = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [[9.0], [5.0]]; saved_subsystem = ss_y)
    zg = Zygote.withgradient(s -> s[1, 2], sol_y)
    @test zg.val == sol_y[1, 2] == 5.0
    @test zg.grad[1].u == [[0.0], [1.0]]
    @test zg.grad[1].prob.p == [0.0]
    @test zg.grad[1].prob.u0 == [0.0, 0.0]
    @test_throws BoundsError sol_y[2, 2]
    @test_throws BoundsError Zygote.withgradient(s -> s[2, 2], sol_y)
    @test_throws BoundsError ChainRulesCore.rrule(Zygote.ZygoteRuleConfig(), getindex, sol_y, 2, 2)

    ss_r = SciMLBase.SavedSubsystem(prob, prob.p, [2, 1])
    sol_r = SciMLBase.build_solution(
        prob, nothing, [0.0, 1.0], [[9.0, 2.0], [4.0, 5.0]]; saved_subsystem = ss_r
    )
    for (i, val, du) in ((1, 4.0, [1.0, 0.0]), (2, 5.0, [0.0, 1.0]))
        zg = Zygote.withgradient(s -> s[i, 2], sol_r)
        @test zg.val == sol_r[i, 2] == val
        @test zg.grad[1].u == [[0.0, 0.0], du]
    end
    for (sel, du) in (
            (1:2, [1.0, 2.0]), ([2, 1], [2.0, 1.0]), ([1, 1], [3.0, 0.0]),
            ([false, true], [0.0, 1.0]), (1:0, [0.0, 0.0]),
        )
        loss = s -> (v = s[sel, 2]; sum(v .* (1.0:length(v))))
        zg = Zygote.withgradient(loss, sol_r)
        @test zg.val == loss(sol_r)
        @test zg.grad[1].u == [[0.0, 0.0], du]
        @test zg.grad[1].prob.u0 == [0.0, 0.0]
    end
    # Zygote has its own `sol[:, j]` adjoint, so the ChainRules rule is called directly
    y, back = ChainRulesCore.rrule(Zygote.ZygoteRuleConfig(), getindex, sol_r, :, 2)
    @test y == [4.0, 5.0]
    @test back([1.0, 2.0])[2].u == [[0.0, 0.0], [1.0, 2.0]]

    # Selectors that direct indexing rejects are rejected by the rule too
    for sel in ((1, 2), CartesianIndex(1))
        @test_throws MethodError sol_r[sel, 2]
        @test_throws MethodError Zygote.withgradient(s -> s[sel, 2], sol_r)
    end

    scalar = SciMLBase.build_solution(
        ODEProblem((u, p, t) -> 0.0, 1.0, (0.0, 1.0)), nothing, [0.0, 1.0], [2.0, 5.0]
    )
    zg = Zygote.withgradient(s -> s[1, 2], scalar)
    @test zg.val == 5.0
    @test zg.grad[1].u == [0.0, 1.0]

    partitioned = ArrayPartition([1.0], [2.0])
    sol_ap = SciMLBase.build_solution(
        ODEProblem((u, p, t) -> zero(u), partitioned, (0.0, 1.0)), nothing, [0.0, 1.0],
        [partitioned, 2 .* partitioned]
    )
    zg = Zygote.withgradient(s -> s[2, 2], sol_ap)
    @test zg.val == 4.0
    @test zg.grad[1].u == [[0.0, 0.0], [0.0, 1.0]]
end

@testset "Saved storage pullbacks preserve empty and populated series" begin
    @testset "state type = $(typeof(u0))" for (u0, sample, weight) in (
            (2.0, 5.0, 1.0), ([2.0, 9.0], [5.0, 4.0], [1.0, 2.0]),
        )
        prob = ODEProblem((u, p, t) -> u, u0, (0.0, 1.0))
        empty_series = typeof(sample)[]
        sol_empty = SciMLBase.build_solution(prob, nothing, Float64[], empty_series; dense = false)
        u, back = Zygote.pullback(s -> s.u, sol_empty)
        @test u === empty_series
        dense_empty = Array{Float64}(undef, size(sample)..., 0)
        @testset "seed type = $(typeof(seed))" for seed in (copy(u), Any[], dense_empty)
            g = only(back(seed))
            @test isempty(g.u)
            @test eltype(g.u) === eltype(u)
            @test eltype(g) === eltype(sol_empty)
            @test ndims(g) == ndims(sol_empty)
            @test size(g) == size(sol_empty)
        end
        @test only(back(ChainRulesCore.ZeroTangent())).u isa ChainRulesCore.AbstractZero
        _, back_pair = Zygote.pullback(s -> (s.u, s.u), sol_empty)
        merged = only(back_pair((Any[], dense_empty)))
        @test merged.u == u
        @test eltype(merged.u) === eltype(u)
        @test size(merged) == size(sol_empty)

        sol = SciMLBase.build_solution(prob, nothing, [0.0], [sample])
        _, back = Zygote.pullback(s -> s.u, sol)
        @test only(back([weight])).u == [weight]
        @test only(back(reshape(collect(weight), size(sample)..., 1))).u == [weight]
        @test only(back([zero(sample)])).u == [zero(sample)]
        @test only(back([nothing])).u == [zero(sample)]
    end
end

mutable struct StorageAdjointParameters
    next::Union{Nothing, StorageAdjointParameters}
    rate::Float64
end

@testset "Saved storage pullbacks leave unused problem data alone" begin
    ts = [0.0, 1.0]
    states = [[2.0, 9.0], [5.0, 4.0]]
    loss(s) = sum(s.u[2])
    @testset "cyclic parameters = $cyclic" for cyclic in (false, true)
        p = StorageAdjointParameters(nothing, 1.0)
        cyclic && (p.next = p)
        prob = ODEProblem((u, p, t) -> p.rate * u, [2.0, 9.0], (0.0, 1.0), p)
        sol = SciMLBase.build_solution(prob, nothing, ts, states)
        zg = Zygote.withgradient(loss, sol)
        @test zg.val == 9.0
        @test zg.grad[1].u == [[0.0, 0.0], [1.0, 1.0]]
        @test zg.grad[1].prob.p isa ChainRulesCore.AbstractZero
        @test zg.grad[1].prob.u0 isa ChainRulesCore.AbstractZero
    end

    bytes = map((1, 100_000)) do n
        prob = ODEProblem((u, p, t) -> u, [2.0, 9.0], (0.0, 1.0), zeros(n))
        sol = SciMLBase.build_solution(prob, nothing, ts, states)
        _, back = Zygote.pullback(loss, sol)
        @test only(back(1.0)).u == [[0.0, 0.0], [1.0, 1.0]]
        @allocated back(1.0)
    end
    @test bytes[2] <= bytes[1] + 4096

    prob = ODEProblem((u, p, t) -> u, [2.0, 9.0], (0.0, 1.0), [7.0])
    sol = SciMLBase.build_solution(prob, nothing, ts, states)
    zg = Zygote.withgradient(s -> loss(s) + s.prob.p[1] + s.prob.u0[1], sol)
    @test zg.val == 18.0
    @test zg.grad[1].u == [[0.0, 0.0], [1.0, 1.0]]
    @test zg.grad[1].prob.p == [1.0]
    @test zg.grad[1].prob.u0 == [1.0, 0.0]
end

@testset "State-only cotangents accumulate to array-shaped solutions" begin
    fn = ODEFunction(
        (u, p, t) -> [0.0, 0.0]; sys = _ResolvedObsSys(),
        observed = (sym, u, p, t) -> 4.0 * u[1],
    )
    prob = ODEProblem(fn, [2.0, 9.0], (0.0, 1.0), [7.0])
    sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [[2.0, 9.0], [5.0, 4.0]])

    for (loss, val, du) in (
            (s -> sum(s[:x]) + sum(s[:y]), 20.0, [[1.0, 1.0], [1.0, 1.0]]),
            # state-only observed plus numeric, with and without a time index
            (s -> s[:state_dep, 2] + s[2, 2], 24.0, [[0.0, 0.0], [4.0, 1.0]]),
            (s -> sum(s[:state_dep]) + s[1, 2], 33.0, [[4.0, 0.0], [5.0, 0.0]]),
            (s -> sum(s[:state_dep]) + sum(s[:x]), 35.0, [[5.0, 0.0], [5.0, 0.0]]),
            (s -> s[1, 2] + s[2, 2], 9.0, [[0.0, 0.0], [1.0, 1.0]]),
            (s -> s[:x, 2] + s[1, 2] + sum(s[:y]), 23.0, [[0.0, 1.0], [2.0, 1.0]]),
            (s -> sum(s.u[2]) + sum(s[:x]), 16.0, [[1.0, 0.0], [2.0, 1.0]]),
            # `Array(s)` returns a solution-shaped cotangent holding the primal `prob`
            (s -> sum(s[:x]) + sum(Array(s)), 27.0, [[2.0, 1.0], [2.0, 1.0]]),
        )
        zg = Zygote.withgradient(loss, sol)
        g = zg.grad[1]
        @test zg.val == val
        @test g isa AbstractArray
        @test g.u == du
        @test g[2] == du[1][2]
        @test g[3] == du[2][1]
    end

    # Problem data still travel in a structural tangent, without primal values
    zg = Zygote.withgradient(s -> sum(s[:x]) + sum(Array(s)) + s.prob.p[1], sol)
    @test zg.val == 34.0
    @test zg.grad[1].u == [[2.0, 1.0], [2.0, 1.0]]
    @test zg.grad[1].prob.p == [1.0]
    zg = Zygote.withgradient(s -> sum(s[:x]) + sum(s[:y]) + s.prob.u0[1], sol)
    @test zg.val == 22.0
    @test zg.grad[1].u == [[1.0, 1.0], [1.0, 1.0]]
    @test zg.grad[1].prob.u0 == [1.0, 0.0]

    matrix = [1.0 3.0; 2.0 4.0]
    sol_m = SciMLBase.build_solution(
        ODEProblem((u, p, t) -> zero(u), matrix, (0.0, 1.0)), nothing, [0.0, 1.0],
        [matrix, 2 .* matrix]
    )
    zg = Zygote.withgradient(s -> sum(s .^ 2) + s[1, 2], sol_m)
    @test zg.val == 152.0
    @test zg.grad[1].u == [[2.0 6.0; 4.0 8.0], [5.0 12.0; 8.0 16.0]]

    # Zygote's GPU array methods must stay unambiguous
    ext = Base.get_extension(SciMLBase, :SciMLBaseZygoteExt)
    @test !any(
        m -> m[1].name === :accum, Test.detect_ambiguities(ext, Zygote; recursive = false)
    )
end

@testset "Direct state_values cotangents preserve array indexing" begin
    fn = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = _SlotZygoteSys())
    prob = ODEProblem(fn, [2.0, 9.0], (0.0, 1.0), [7.0])
    ts = [0.0, 1.0]
    us = [[2.0, 9.0], [5.0, 4.0]]
    sol = SciMLBase.build_solution(prob, nothing, ts, us)

    for (loss, val, du) in (
            (
                s -> sum(SymbolicIndexingInterface.state_values(s, 1)) +
                    sum(SymbolicIndexingInterface.state_values(s, 2)), 20.0,
                [[1.0, 1.0], [1.0, 1.0]],
            ),
            (
                s -> sum(SymbolicIndexingInterface.state_values(s, 2)), 9.0,
                [[0.0, 0.0], [1.0, 1.0]],
            ),
            (
                s -> sum(SymbolicIndexingInterface.state_values(s, 2)) + s[:x, 1], 11.0,
                [[1.0, 0.0], [1.0, 1.0]],
            ),
        )
        zg = Zygote.withgradient(loss, sol)
        g = zg.grad[1]
        @test zg.val == val
        @test g isa AbstractArray
        @test g.u == du
        @test g[2] == du[1][2]
        @test g[3] == du[2][1]
        @test g[4] == du[2][2]
    end

    ss_r = SciMLBase.SavedSubsystem(prob, prob.p, [2, 1])
    sol_r = SciMLBase.build_solution(
        prob, nothing, ts, [[9.0, 2.0], [4.0, 5.0]]; saved_subsystem = ss_r
    )
    zr = Zygote.withgradient(
        s -> SymbolicIndexingInterface.state_values(s, 2)[1] +
            2.0 * SymbolicIndexingInterface.state_values(s, 2)[2], sol_r
    )
    gr = zr.grad[1]
    @test zr.val == 13.0
    @test gr isa AbstractArray
    @test gr.u == [[0.0, 0.0], [2.0, 1.0]]
    @test gr[2] == 0.0
    @test gr[3] == 2.0
    @test gr[4] == 1.0

    _, ss_x = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:x])
    sol_x = SciMLBase.build_solution(
        prob, nothing, ts, [[2.0], [5.0]]; saved_subsystem = ss_x
    )
    zx = Zygote.withgradient(s -> sum(SymbolicIndexingInterface.state_values(s, 2)), sol_x)
    gx = zx.grad[1]
    @test zx.val == 14.0
    @test gx.u == [[0.0], [1.0]]
    @test gx.prob.u0 == [0.0, 1.0]

    # Reads of saved states alone leave `u0` out, so the gradient stays array-shaped
    for loss in (
            s -> s[:x, 1] + s[:x, 2],
            s -> s[:x, 1] + s[1, 2],
            s -> sum(s[[:x], 1]) + s[:x, 2],
            s -> s[(:x,), 1][1] + s[1, 2],
            s -> SymbolicIndexingInterface.state_values(s, 1)[1] + s[:x, 2],
        )
        zs = Zygote.withgradient(loss, sol_x)
        gs = zs.grad[1]
        @test zs.val == 7.0
        @test gs isa AbstractArray
        @test gs.u == [[1.0], [1.0]]
        @test gs[2] == 1.0
    end

    zxm = Zygote.withgradient(
        s -> s[:x, 1] + sum(SymbolicIndexingInterface.state_values(s, 2)) + s.prob.p[1], sol_x
    )
    gxm = zxm.grad[1]
    @test zxm.val == 23.0
    @test gxm.u == [[1.0], [1.0]]
    @test gxm.prob.p == [1.0]
    @test gxm.prob.u0 == [0.0, 1.0]

    zm = Zygote.withgradient(
        s -> sum(SymbolicIndexingInterface.state_values(s, 2)) + s[:x, 1] +
            s.prob.p[1] + s.prob.u0[1], sol
    )
    gm = zm.grad[1]
    @test zm.val == 20.0
    @test gm.u == [[1.0, 0.0], [1.0, 1.0]]
    @test gm.prob.p == [1.0]
    @test gm.prob.u0 == [1.0, 0.0]
end

@testset "Direct state_values cotangents with no saved tuple states" begin
    sys = SymbolCache(
        [:x, :y], [:d], :t;
        timeseries_parameters = Dict(:d => SymbolicIndexingInterface.ParameterTimeseriesIndex(1, 1)),
    )
    u0 = (2.0, 9.0)
    prob = ODEProblem(ODEFunction((u, p, t) -> u; sys), u0, (0.0, 1.0), [7.0])
    function loss(s)
        x, y = SymbolicIndexingInterface.state_values(s, 2)
        return 2.0 * x + 3.0 * y
    end

    @testset "save_idxs = $selection" for selection in ([:d], Int[])
        idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selection)
        @test isempty(idxs)
        sol = SciMLBase.build_solution(
            prob, nothing, [0.0, 1.0], [Float64[], Float64[]]; saved_subsystem = ss,
        )

        @testset "Direct rule" begin
            value, back = ChainRulesCore.rrule(SymbolicIndexingInterface.state_values, sol, 2)
            @test value === u0
            seed = ChainRulesCore.Tangent{typeof(u0)}(2.0, 3.0)
            _, g, _ = back(seed)
            @test g.prob.u0 === seed
            @test g.u == [Float64[], Float64[]]
            _, gzero, _ = back((0.0, 0.0))
            @test gzero isa AbstractArray
            @test gzero.u == [Float64[], Float64[]]
        end

        @testset "Zygote" begin
            value, back = Zygote.pullback(loss, sol)
            @test value == 31.0
            for scale in (1.0, 3.0, 1.0)
                g = only(back(scale))
                @test g.prob.u0 === (2.0 * scale, 3.0 * scale)
                @test g.u == [Float64[], Float64[]]
            end
            zg = Zygote.withgradient(s -> loss(s) + sum(SymbolicIndexingInterface.state_values(s, 1)), sol)
            @test zg.val == 42.0
            @test zg.grad[1].prob.u0 === (3.0, 4.0)
            @test zg.grad[1].u == [Float64[], Float64[]]
        end
    end
end

@testset "Direct state_values cotangents with keyed tuple states" begin
    sys = SymbolCache(
        [:x, :y], [:d], :t;
        timeseries_parameters = Dict(:d => SymbolicIndexingInterface.ParameterTimeseriesIndex(1, 1)),
    )
    u0 = (Dict(:x => 2.0, :y => 9.0), 11.0)
    prob = ODEProblem(ODEFunction((u, p, t) -> u; sys), u0, (0.0, 1.0), [7.0])
    function loss(s)
        state, scalar = SymbolicIndexingInterface.state_values(s, 2)
        return 2.0 * state[:x] + 3.0 * scalar
    end

    @testset "save_idxs = $selection" for selection in ([:d], Int[])
        idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selection)
        @test isempty(idxs)
        sol = SciMLBase.build_solution(
            prob, nothing, [0.0, 1.0], [Float64[], Float64[]]; saved_subsystem = ss,
        )
        @testset "Direct rule" begin
            value, back = ChainRulesCore.rrule(SymbolicIndexingInterface.state_values, sol, 2)
            @test value == u0
            for (seed, scalar) in ((Dict(:x => 2.0), 3.0), (Dict(:x => 0.0), 0.0))
                _, g, _ = back((seed, scalar))
                @test g.u == [Float64[], Float64[]]
                if iszero(scalar)
                    @test g isa AbstractArray
                else
                    @test g.prob.u0[1] == seed
                    @test g.prob.u0[2] === scalar
                end
            end
        end
        @testset "Zygote" begin
            zg = Zygote.withgradient(loss, sol)
            @test zg.val == 37.0
            @test zg.grad[1].prob.u0 == (Dict(:x => 2.0), 3.0)
            @test zg.grad[1].u == [Float64[], Float64[]]
        end
    end
end

# A solution type whose `state_values` are decoded, unrelated to its `u`
struct _DecodedZygoteSol{U, T, P, SS} <: SciMLBase.AbstractTimeseriesSolution{Float64, 2, U}
    u::U
    t::T
    prob::P
    saved_subsystem::SS
    decoded::Vector{Vector{Float64}}
end
SymbolicIndexingInterface.state_values(s::_DecodedZygoteSol) = s.decoded
function SymbolicIndexingInterface.state_values(
        s::_DecodedZygoteSol, i::Union{Integer, CartesianIndex}
    )
    return s.decoded[only(Tuple(i))]
end

@testset "Projected getters differentiate a custom `state_values` accessor" begin
    fn = ODEFunction((u, p, t) -> [0.0, 0.0]; sys = SymbolCache([:x, :y], [:p], :t))
    prob = ODEProblem(fn, [2.0, 9.0], (0.0, 1.0), [7.0])
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:x])
    decoded_solution(v) =
        _DecodedZygoteSol([[99.0], [98.0]], [0.0, 1.0], prob, ss, [[10.0], v])
    getter = SymbolicIndexingInterface.getsym(decoded_solution([11.0]), :(2 * x))

    for i in (2, CartesianIndex(2))
        zg = Zygote.withgradient(v -> getter(decoded_solution(v), i), [11.0])
        @test zg.val == 22.0
        @test zg.grad[1] == [2.0]
    end
    zg = Zygote.withgradient(
        v -> SymbolicIndexingInterface.state_values(decoded_solution(v), 2)[1], [11.0]
    )
    @test zg.val == 11.0
    @test zg.grad[1] == [1.0]
end

function _warm_pullback_bytes(loss, sol)
    Zygote.pullback(loss, sol)[2](1.0)
    back = Zygote.pullback(loss, sol)[2]
    return @allocated back(1.0)
end

@testset "Repeated symbolic reads do not copy the state series" begin
    n = 128
    sys = SymbolCache([Symbol(:x, i) for i in 1:n], [:p], :t)
    prob = ODEProblem(ODEFunction((u, p, t) -> zero(u); sys), ones(n), (0.0, 1.0), [7.0])
    us = [fill(Float64(j), n) for j in 1:n]
    sol = SciMLBase.build_solution(prob, nothing, collect(range(0.0, 1.0, n)), us)
    series_bytes = @allocated map(zero, sol.u)
    du = [j <= 4 ? [i == 1 ? 2.0 * j : 0.0 for i in 1:n] : zeros(n) for j in 1:n]

    variable_loss = s -> s[:x1, 1]^2 + s[:x1, 2]^2 + s[:x1, 3]^2 + s[:x1, 4]^2
    obs = :(1 * x1)
    observed_loss = s -> s[obs, 1]^2 + s[obs, 2]^2 + s[obs, 3]^2 + s[obs, 4]^2
    for loss in (variable_loss, observed_loss)
        zg = Zygote.withgradient(loss, sol)
        @test zg.val == 30.0
        @test zg.grad[1].u == du
        @test zg.grad[1] isa AbstractArray
        # Each of the four reads scatters one series and is accumulated once
        @test _warm_pullback_bytes(loss, sol) < 3 * 4 * series_bytes
    end
end
