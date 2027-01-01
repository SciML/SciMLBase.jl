using ModelingToolkit, OrdinaryDiffEq, SymbolicIndexingInterface, Test, ForwardDiff, SciMLBase
using ModelingToolkit: t_nounits as t, D_nounits as D
using OrdinaryDiffEqBDF: DFBDF
using SciMLSensitivity: InterpolatingAdjoint, ReverseDiffVJP
using StochasticDiffEq: SOSRI
using ChainRulesCore: ChainRulesCore
using Zygote: Zygote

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
    @test zg_dp.grad[1].prob.p == [2.0]
    zg_ds = Zygote.withgradient(s -> s[:state_dep, 2], dsol)
    @test zg_ds.val == 70.0
    @test zg_ds.grad[1].u == [[0.0, 0.0], [14.0, 0.0]]
    @test zg_ds.grad[1].prob.p == [10.0]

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
