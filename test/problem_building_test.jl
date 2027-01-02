using Test, SciMLBase, SymbolicIndexingInterface, Accessors, StaticArrays, ConstructionBase

function simplependulum!(du, u, p, t)
    θ = u[1]
    dθ = u[2]
    du[1] = dθ
    return du[2] = -9.81 * sin(θ)
end
function bc!(residual, u, p, t)
    residual[1] = u[1][1] + pi / 2
    return residual[2] = u[end][1] - pi / 2
end
prob_bvp = BVProblem(simplependulum!, bc!, [pi / 2, pi / 2], (0, 1.0))
@test prob_bvp.tspan === (0.0, 1.0)

@testset "Structured ODE problem interfaces" begin
    steady_prob = SteadyStateProblem((u, p, t) -> p * u, 1.0, 2.0)
    @test current_time(steady_prob) === Inf

    incrementing_model! = (du, u, p, t, alpha = true, beta = false) ->
    (du .= alpha .* p .* u .+ beta .* du)
    incrementing_f = IncrementingODEFunction{true}(incrementing_model!)
    du = [10.0, 20.0]
    incrementing_f(du, [2.0, 4.0], -0.5, 0.0, 2.0, 1.0)
    @test du == [8.0, 16.0]

    incrementing_prob = IncrementingODEProblem(
        incrementing_f, [2.0, 4.0], (0.0, 1.0), -0.5
    )
    @test incrementing_prob isa ODEProblem
    @test incrementing_prob.f === incrementing_f
    @test incrementing_prob.problem_type isa IncrementingODEProblem{true}
    @test isinplace(incrementing_prob)

    specialized_incrementing_f = IncrementingODEFunction{
        true, SciMLBase.NoSpecialize,
    }(incrementing_model!)
    @test SciMLBase.specialization(specialized_incrementing_f) === SciMLBase.NoSpecialize
end

# Bare ODEProblem(SplitFunction, u0, tspan) must allocate `_func_cache` for iip,
# matching SplitODEProblem (otherwise f(du,u,p,t) hits ndims(::Type{Nothing})).
@testset "ODEProblem(SplitFunction) allocates _func_cache" begin
    f1! = (du, u, p, t) -> (du .= u)
    f2! = (du, u, p, t) -> (du .= -u)
    u0 = [1.0, 2.0]
    sf = SplitFunction(f1!, f2!)
    @test sf._func_cache === nothing
    @test_throws ArgumentError sf(similar(u0), u0, nothing, 0.0)

    prob = ODEProblem(sf, u0, (0.0, 1.0))
    @test prob.f._func_cache !== nothing
    du = zeros(2)
    # combined rhs is f1 + f2 = u + (-u) = 0
    prob.f(du, u0, nothing, 0.0)
    @test du ≈ zeros(2)

    # SplitODEProblem path still works and keeps a cache
    prob_split = SplitODEProblem(f1!, f2!, u0, (0.0, 1.0))
    @test prob_split.f._func_cache !== nothing
    du2 = zeros(2)
    prob_split.f(du2, u0, nothing, 0.0)
    @test du2 ≈ zeros(2)

    # out-of-place SplitFunction needs no cache
    f1 = (u, p, t) -> u
    f2 = (u, p, t) -> -u
    sf_oop = SplitFunction(f1, f2)
    @test sf_oop._func_cache === nothing
    prob_oop = ODEProblem(sf_oop, 1.0, (0.0, 1.0))
    @test prob_oop.f(1.0, nothing, 0.0) == 0.0
end

# `_func_cache` must not alias `u0`: `f1` is evaluated into the cache, so an
# aliased buffer overwrites the initial condition on every combined `f` call
# and returns a wrong sum when called at `u0` itself.
@testset "SplitFunction _func_cache does not alias u0" begin
    f1! = (du, u, p, t) -> (du .= 2 .* u)
    f2! = (du, u, p, t) -> (du .= u)

    for build in (
            (u0) -> SplitODEProblem(f1!, f2!, u0, (0.0, 1.0)),
            (u0) -> ODEProblem(SplitFunction(f1!, f2!), u0, (0.0, 1.0)),
        )
        u0 = [1.0, 2.0]
        prob = build(u0)
        @test SciMLBase.get_tmp(prob.f._func_cache, u0) !== u0

        # evaluation at u0 itself: f1 + f2 = 3u
        du = zeros(2)
        prob.f(du, u0, nothing, 0.0)
        @test du == [3.0, 6.0]
        @test u0 == [1.0, 2.0]

        # evaluation at another state must not touch u0 either
        prob.f(du, [5.0, 7.0], nothing, 0.0)
        @test du == [15.0, 21.0]
        @test u0 == [1.0, 2.0]
    end
end

@testset "`constructorof` tests" begin
    probs = []

    function lorenz!(du, u, p, t)
        du[1] = p[1] * (u[2] - u[1])
        du[2] = u[1] * (p[2] - u[3]) - u[2]
        du[3] = u[1] * u[2] - p[3] * u[3]
    end
    u0 = [1.0; 2.0; 3.0]
    du0 = similar(u0)
    p = [10.0, 20.0, 30.0]
    tspan = (0.0, 100.0)
    lorenz!(du0, u0, p, tspan[1])
    sys = SymbolCache([:x, :y, :z], [:a, :b, :c], :t)
    fn = ODEFunction(lorenz!; sys)
    push!(probs, ODEProblem(fn, u0, tspan, p))

    function daelorenz!(resid, du, u, p, t)
        lorenz!(resid, u, p, t)
        resid .-= du
    end
    fn = DAEFunction(daelorenz!; sys)
    push!(probs, DAEProblem(fn, du0, u0, tspan, p))

    function ddelorenz!(du, u, h, p, t)
        du[1] = p[1] * (u[2] - u[1])
        du[2] = u[1] * (p[2] - u[3]) - u[2]
        du[3] = u[1] * u[2] - p[3] * u[3]
    end

    function history(p, t)
        return u0 .- t
    end

    fn = DDEFunction(ddelorenz!; sys)
    push!(probs, DDEProblem(fn, u0, history, tspan, p))

    function noise!(du, u, p, t)
        du .= 0.1u
    end
    fn = SDEFunction(lorenz!, noise!; sys)
    push!(probs, SDEProblem(fn, u0, tspan, p))

    fn = SDDEFunction(ddelorenz!, noise!; sys)
    push!(probs, SDDEProblem(fn, noise!, u0, history, tspan, p))

    function nllorenz!(du, u, p)
        lorenz!(du, u, p, 0.0)
    end

    fn = NonlinearFunction(nllorenz!; sys)
    push!(probs, NonlinearProblem(fn, u0, p))
    push!(probs, NonlinearLeastSquaresProblem(fn, u0, p))

    @testset "$(SciMLBase.parameterless_type(typeof(prob)))" for prob in probs
        newprob = @reset prob.u0 = u0 .+ 1
        @test typeof(newprob) == typeof(prob)
    end

    @testset "rebuilding a function keeps its specialization" begin
        for specialize in (
                SciMLBase.FullSpecialize, SciMLBase.NoSpecialize,
                SciMLBase.AutoSpecialize,
            )
            fn = ODEFunction{true, specialize}(lorenz!; sys)
            newfn = @set fn.initialization_data = nothing
            @test SciMLBase.specialization(newfn) === specialize
            prob = ODEProblem(fn, u0, tspan, p)
            newprob = @set prob.f.initialization_data = nothing
            @test SciMLBase.specialization(newprob.f) === specialize
        end

        # the field parameters are still narrowed to the new values' types, so a
        # rebuild after `widen_bounded_type_params` gets the concrete type back
        fn = ODEFunction{true, SciMLBase.FullSpecialize}(lorenz!; sys)
        widened = SciMLBase.widen_bounded_type_params(fn)
        @test typeof(widened) != typeof(fn)
        @test typeof(@set widened.jac = fn.jac) == typeof(fn)

        # a partially specified type fills in what it leaves unbound
        args = map(name -> getfield(fn, name), fieldnames(typeof(fn)))
        newfn = ConstructionBase.constructorof(ODEFunction{true})(args...)
        @test SciMLBase.specialization(newfn) === SciMLBase.DEFAULT_SPECIALIZATION
        @test isconcretetype(typeof(newfn))
        newfn = ConstructionBase.constructorof(ODEFunction{true, SciMLBase.FullSpecialize})(args...)
        @test typeof(newfn) == typeof(fn)
    end
end

@testset "getproperties avoids broadcast on SciML functions" begin
    function lorenz!(du, u, p, t)
        du[1] = p[1] * (u[2] - u[1])
        du[2] = u[1] * (p[2] - u[3]) - u[2]
        du[3] = u[1] * u[2] - p[3] * u[3]
    end
    f = ODEFunction(lorenz!)
    props = SciMLBase.getproperties(f)
    @test props isa NamedTuple
    @test keys(props) == fieldnames(typeof(f))
    @test props.f === f.f
    @test remake(ODEProblem(f, [1.0, 0.0, 0.0], (0.0, 1.0)); u0 = [2.0, 0.0, 0.0]).u0 ==
        [2.0, 0.0, 0.0]

    df = DynamicalODEFunction(lorenz!, lorenz!)
    dprops = SciMLBase.getproperties(df)
    @test keys(dprops) == fieldnames(typeof(df))
    @test dprops.f1 === df.f1
end

const ALIAS_SPECIFIER_TYPES = (
    SciMLBase.LinearAliasSpecifier,
    SciMLBase.NonlinearAliasSpecifier,
    SciMLBase.ODEAliasSpecifier,
    SciMLBase.RODEAliasSpecifier,
    SciMLBase.SDEAliasSpecifier,
    SciMLBase.DAEAliasSpecifier,
    SciMLBase.DDEAliasSpecifier,
    SciMLBase.SDDEAliasSpecifier,
    SciMLBase.BVPAliasSpecifier,
    SciMLBase.OptimizationAliasSpecifier,
    SciMLBase.IntegralAliasSpecifier,
    SciMLBase.DiscreteAliasSpecifier,
    SciMLBase.ImplicitDiscreteAliasSpecifier,
    SciMLBase.AnalyticalAliasSpecifier,
    SciMLBase.SteadyStateAliasSpecifier,
)

function alias_specifier_with_policy(T, alias)
    return if T === SciMLBase.IntegralAliasSpecifier
        T(nothing, nothing, alias)
    else
        T(; alias)
    end
end

@testset "Alias specifier interface" begin
    @testset "$(nameof(T))" for T in ALIAS_SPECIFIER_TYPES
        @test T <: SciMLBase.AbstractAliasSpecifier

        default_spec = alias_specifier_with_policy(T, nothing)
        @test all(isnothing(getfield(default_spec, name)) for name in fieldnames(T))

        alias_spec = alias_specifier_with_policy(T, true)
        @test all(getfield(alias_spec, name) === true for name in fieldnames(T))

        noalias_spec = alias_specifier_with_policy(T, false)
        @test all(getfield(noalias_spec, name) === false for name in fieldnames(T))
    end
end

@testset "DAEProblem{iip, specialize} two-parameter constructor" begin
    function simple_dae!(resid, du, u, p, t)
        resid[1] = du[1] - u[1]
        resid[2] = u[1] + u[2] - 1.0
        return nothing
    end
    du0 = [1.0, 0.0]
    u0 = [1.0, 0.0]
    tspan = (0.0, 1.0)

    # Construction succeeds and locks in FullSpecialize
    prob = DAEProblem{true, SciMLBase.FullSpecialize}(simple_dae!, du0, u0, tspan)
    @test prob isa DAEProblem
    @test prob.f isa DAEFunction{true, SciMLBase.FullSpecialize}
    @test SciMLBase.specialization(prob.f) === SciMLBase.FullSpecialize
    @test SciMLBase.isinplace(prob) === true
    @test prob.du0 == du0
    @test prob.u0 == u0
    @test prob.tspan === (0.0, 1.0)

    # With explicit parameters and kwargs
    prob_p = DAEProblem{true, SciMLBase.FullSpecialize}(
        simple_dae!, du0, u0, tspan, 1.0; differential_vars = [true, false]
    )
    @test prob_p.p === 1.0
    @test prob_p.differential_vars == [true, false]
    @test SciMLBase.specialization(prob_p.f) === SciMLBase.FullSpecialize

    # f is callable through the wrapped DAEFunction
    resid = zeros(2)
    prob.f(resid, du0, u0, nothing, 0.0)
    @test resid[1] ≈ du0[1] - u0[1]
    @test resid[2] ≈ u0[1] + u0[2] - 1.0
end

@testset "Concrete DAE initial derivative" begin
    deferred = (p, t) -> [1.0]
    @test SciMLBase.isconcretedu0((; u0 = deferred, du0 = [1.0]), 0.0, (;))
    @test !SciMLBase.isconcretedu0((; u0 = [1.0], du0 = deferred), 0.0, (;))
    @test !SciMLBase.isconcretedu0((; u0 = [1.0], du0 = nothing), 0.0, (;))
end

@testset "DynamicalDDEFunction constructors" begin
    f1(u, h, p, t) = u
    f2(u, h, p, t) = -u
    initialization_data = Ref(:initialization_data)
    wrapped_f1 = DDEFunction{false}(f1; initialization_data)

    for specialize in (SciMLBase.FullSpecialize, SciMLBase.NoSpecialize)
        f = DynamicalDDEFunction{false, specialize}(wrapped_f1, f2)
        @test f isa DynamicalDDEFunction{false, specialize}
        @test f.initialization_data === initialization_data
    end

    f = DynamicalDDEFunction{false}(;
        f1, f2, mass_matrix = nothing, analytic = nothing, tgrad = nothing,
        jac = nothing, jvp = nothing, vjp = nothing, jac_prototype = nothing,
        sparsity = nothing, Wfact = nothing, Wfact_t = nothing, paramjac = nothing,
        observed = nothing, colorvec = nothing, sys = nothing
    )
    @test f isa DynamicalDDEFunction{false, SciMLBase.FullSpecialize}
    @test f.sparsity === nothing
end

# test for tspan promotion in DiscreteProblem
let
    p = (0.1 / 1000, 0.01)
    u₀ = [1.0]
    tspan = (0.0, 1.0)
    dprob = DiscreteProblem(u₀, tspan, p)
    @test dprob.tspan === (0.0, 1.0)

    dprob2 = DiscreteProblem(u₀, 1.0, p)
    @test dprob.tspan === (0.0, 1.0)

    dprob3 = DiscreteProblem(u₀, [0.0, 1.0], p)
    @test dprob.tspan === (0.0, 1.0)

    dprob4 = DiscreteProblem{true}(nothing, nothing, p)
    dprob4b = DiscreteProblem{true}(nothing, nothing)
    dprob5 = DiscreteProblem{true}(SciMLBase.DISCRETE_INPLACE_DEFAULT, u₀, tspan, p)
    dprob6 = DiscreteProblem{true}(SciMLBase.DISCRETE_INPLACE_DEFAULT, u₀, tspan)
    dprob7 = DiscreteProblem{true}((du, u, p, t) -> du[1] = 0, u₀, tspan)
    @test dprob7.u0 === u₀
    @test dprob7.tspan === tspan
    dprob8 = DiscreteProblem{true}(nothing, u₀, tspan)
    @test dprob8.u0 === u₀
    @test dprob8.tspan === tspan
end

@testset "SCCNonlinearProblem with static arrays" begin
    function f1(u, p)
        y = u[1]
        x = p[1]
        return SA[1 - y^2 - x^2]
    end

    function f2(u, p)
        yt = u[1]
        x, xt, y = p
        return SA[-2y * yt - 2x * xt]
    end

    function f3(u, p)
        lam = u[1]
        x, xt, y, yt = p
        return SA[-2xt^2 - 2yt^2 - 2y * (-1 + y * lam) - 2x^2 * lam]
    end

    explicit1 = Returns(nothing)
    function explicit2(p, sols)
        p[3] = sols[1].u[1]
    end
    function explicit3(p, sols)
        p[4] = sols[2].u[1]
    end

    p = [1.0, 0.0, NaN, NaN]
    prob1 = NonlinearProblem(f1, SA[1.0], p)
    prob2 = NonlinearProblem(f2, SA[0.0], p)
    prob3 = NonlinearProblem(f3, SA[1.0], p)
    sccprob = SCCNonlinearProblem(
        (prob1, prob2, prob3), (explicit1, explicit2, explicit3), p, true
    )

    @test !SciMLBase.isinplace(sccprob)
    @test sccprob isa SCCNonlinearProblem{SVector{3, Float64}}
    @test state_values(sccprob) isa SVector{3, Float64}
    @test sccprob.p === prob1.p === prob2.p === prob3.p
    @test sccprob.u0 === SA[1.0, 0.0, 1.0]

    sccprob2 = @inferred remake(sccprob; u0 = SA[2.0, 1.0, 2.0])
    @test !SciMLBase.isinplace(sccprob2)
    @test sccprob2 isa SCCNonlinearProblem{SVector{3, Float64}}
    @test state_values(sccprob2) isa SVector{3, Float64}
    @test sccprob2.u0 === SA[2.0, 1.0, 2.0]

    @test_throws ArgumentError NonlinearProblem(sccprob)
    @test_throws ArgumentError SciMLBase.ImmutableNonlinearProblem(sccprob)
end

@testset "SCCNonlinearProblem u0 property and flat conversions" begin
    f(u, p) = u .- p
    p = [3.0]
    sccprob = SCCNonlinearProblem(
        (NonlinearProblem(f, [1.0, 2.0], p), NonlinearProblem(f, [4.0], p)),
        (Returns(nothing), Returns(nothing)), p, true
    )
    @test hasproperty(sccprob, :u0)
    @test sccprob.u0 == [1.0, 2.0, 4.0]
    @test sccprob.u0 !== sccprob.u0
    sccprob.u0 .= 0.0
    @test sccprob.u0 == [1.0, 2.0, 4.0]
    set_state!(sccprob, 5.0, 3)
    @test sccprob.u0 == [1.0, 2.0, 5.0]
    @test sccprob.probs[2].u0 == [5.0]

    @test_throws ArgumentError NonlinearProblem(sccprob)
    @test_throws ArgumentError SciMLBase.ImmutableNonlinearProblem(sccprob)

    sccprob2 = remake(sccprob; u0 = [7.0, 8.0, 9.0])
    @test sccprob2 isa SCCNonlinearProblem
    @test sccprob2.u0 == [7.0, 8.0, 9.0]
    @test sccprob2.probs[1].u0 == [7.0, 8.0]

    nlprob = NonlinearProblem(f, [1.0], p)
    @test NonlinearProblem(SciMLBase.ImmutableNonlinearProblem(nlprob)).u0 == [1.0]

    linprob = LinearProblem([2.0;;], [4.0])
    linscc = SCCNonlinearProblem((linprob,), (Returns(nothing),))
    @test linscc.u0 === nothing
    @test_throws ArgumentError NonlinearProblem(linscc)
end

struct SCCObservedSystem{C}
    cache::C
end
SymbolicIndexingInterface.symbolic_container(sys::SCCObservedSystem) = sys.cache
SymbolicIndexingInterface.is_observed(::SCCObservedSystem, sym) = sym == :(3p)
SymbolicIndexingInterface.observed(::SCCObservedSystem, ::Expr) = (u, p) -> 3p[1]

@testset "SCC full-system symbolic access" begin
    p = [2.0]
    nonlinear = NonlinearProblem((u, p) -> u .- p, [7.0, 8.0], p)
    linear = LinearProblem([2.0;;], [4.0], p)
    blocks = (nonlinear, linear)
    funs = (Returns(nothing), Returns(nothing))
    prob = SCCNonlinearProblem(blocks, funs, p, true; sys = SymbolCache([:x, :y, :l], [:p]))
    @test prob[:x] == 7.0
    @test getsym(prob, :(2x))(prob) == 14.0
    prob[:x] = 99.0
    @test nonlinear.u0 == [99.0, 8.0]
    sys = SCCObservedSystem(SymbolCache([:x, :y, :l], [:p]))
    observed_prob = SCCNonlinearProblem(blocks, funs, p, true; sys)
    @test getsym(observed_prob, :(3p))(observed_prob) == 6.0
end

struct SCCLinearTestSys{C}
    cache::C
end
SymbolicIndexingInterface.symbolic_container(sys::SCCLinearTestSys) = sys.cache
function SciMLBase.get_new_A_b(::SCCLinearTestSys, f, p, A, b; kwargs...)
    A .= p[1]
    return A, b
end

@testset "SCCNonlinearProblem remake with guess-less blocks in a Vector" begin
    p = [1.0]
    f = SciMLBase.SymbolicLinearInterface(;
        update_Ab = nothing, sys = SCCLinearTestSys(SymbolCache([:x], [:k])),
        observed = nothing, metadata = nothing
    )
    lin = LinearProblem([1.0;;], [4.0], p; f)
    prob = SCCNonlinearProblem([lin], [Returns(nothing)], p, true)

    remade = remake(prob; p = [2.0])
    @test typeof(remade.probs) == typeof(prob.probs)
    @test remade.probs[1].p === remade.p
    @test remade.probs[1].A == [2.0;;]
    @test lin.A == [1.0;;]
    @test state_values(remake(prob; u0 = [3.0])) === nothing

    unaliased = SCCNonlinearProblem([lin], [Returns(nothing)], p, false)
    @test remake(unaliased; u0 = [3.0]).probs[1] === lin

    nl = NonlinearProblem((u, p) -> u .- p, [1.0], p)
    mixed = SCCNonlinearProblem([lin, nl], [Returns(nothing), Returns(nothing)], p, true)
    remade = remake(mixed; u0 = [7.0], p = [5.0])
    @test map(state_values, remade.probs) == [nothing, [7.0]]
    @test all(block -> block.p === remade.p, remade.probs)
end

@testset "SCCNonlinearProblem remake preserves Vector container eltype" begin
    f(u, p) = [u[1]^2 - p[1]]
    p = [2.0]
    prob1 = NonlinearProblem(f, [1.0], p)
    prob2 = NonlinearProblem(f, [0.5], p)
    sccprob = SCCNonlinearProblem(
        Any[prob1, prob2], Any[Returns(nothing), Returns(nothing)], p, true
    )
    @test sccprob.probs isa Vector{Any}

    # `map` would narrow homogeneous blocks to `Vector{NonlinearProblem}`.
    sccprob2 = remake(sccprob; u0 = [1.5, 0.5])
    @test sccprob2.probs isa Vector{Any}
    @test state_values(sccprob2) == [1.5, 0.5]

    # A concretely typed container keeps remaking correctly.
    sccprob3 = SCCNonlinearProblem(
        [prob1, prob2], [Returns(nothing), Returns(nothing)], p, true
    )
    sccprob4 = remake(sccprob3; u0 = [1.5, 0.5])
    @test state_values(sccprob4) == [1.5, 0.5]

    # A narrow abstract container whose rebuilt blocks fit keeps its eltype.
    probd = NonlinearProblem((u, p) -> [u[1]^2 - p[1]], [1.0], p)
    U = Union{typeof(prob1), typeof(probd)}
    sccprob5 = SCCNonlinearProblem(
        U[prob1, probd], Any[Returns(nothing), Returns(nothing)], p, true
    )
    sccprob6 = remake(sccprob5; u0 = [1.5, 0.5])
    @test sccprob6.probs isa Vector{U}
    @test state_values(sccprob6) == [1.5, 0.5]
end

struct SCCRefreshSys{C}
    cache::C
end
SymbolicIndexingInterface.symbolic_container(sys::SCCRefreshSys) = sys.cache
function SciMLBase.get_new_A_b(::SCCRefreshSys, f, p, A, b; kwargs...)
    b .= p[1]
    return A, b
end

nonlinear_block(u0, p) = NonlinearProblem((u, p) -> u .- p[1], u0, p)
guessless_block(p) = LinearProblem([1.0 0.0; 0.0 1.0], [p[1], p[1]], p)
const_funs(blocks) = map(_ -> Returns(nothing), blocks)

@testset "SCCNonlinearProblem compact state with guess-less blocks" begin
    p = [2.0]
    x = nonlinear_block([7.0], p)
    y = nonlinear_block([8.0], p)
    lin = guessless_block(p)
    @testset "block order $name" for (name, blocks, syms) in (
                ("linear first", (lin, x, y), [:l1, :l2, :x, :y]),
                ("linear middle", (x, lin, y), [:x, :l1, :l2, :y]),
                ("linear last", (x, y, lin), [:x, :y, :l1, :l2]),
            ), container in (identity, collect)

        blocks = container(map(deepcopy, blocks))
        sys = SymbolCache(syms, [:p])
        prob = SCCNonlinearProblem(blocks, const_funs(blocks), p, true; sys)
        @test prob.u0 == [7.0, 8.0]
        @test prob[:x] == 7.0
        @test prob[:y] == 8.0
        @test prob[:l2] === nothing
        @test prob[[:y, :x]] == [8.0, 7.0]
        @test getsym(sys, :y)(prob) == 8.0
        @test getsym(prob, :(10x + y + p))(prob) == 80.0
        @test getsym(prob, :(2p))(prob) == 4.0

        # A separate buffer holding every unknown keeps full-system positions
        full = Float64[findfirst(==(s), (:l1, :l2, :x, :y)) for s in syms]
        @test getsym(prob, :(10x + y))(ProblemState(; u = full, p)) == 34.0

        newu, newp = setsym_oop(prob, :y)(prob, 99.0)
        @test newu == [7.0, 99.0]
        @test newp == [2.0]
        newu, newp = setsym_oop(prob, [:p, :x])(prob, [3.0, 99.0])
        @test newu == [99.0, 8.0]
        @test newp == [3.0]
        @test_throws ArgumentError setsym_oop(prob, :l1)(prob, 1.0)
        @test prob.u0 == [7.0, 8.0]

        @test remake(prob; u0 = [:y => 80.0]).u0 == [7.0, 80.0]
        @test remake(prob; u0 = [:x => 70.0], p = [:p => 3.0]).u0 == [70.0, 8.0]
        @test remake(prob; u0 = [:y => :(2x)]).u0 == [7.0, 14.0]
        @test_throws ArgumentError remake(prob; u0 = [:l1 => 1.0])
        @test remake(prob; u0 = [1.0, 2.0]).u0 == [1.0, 2.0]
        # e.g. warm starting from a solution, which holds every unknown
        @test remake(prob; u0 = full).u0 == [3.0, 4.0]

        prob[:y] = 80.0
        @test prob.u0 == [7.0, 80.0]
        setsym(prob, :x)(prob, 70.0)
        @test prob.u0 == [70.0, 80.0]
        @test_throws ArgumentError prob[:l1] = 1.0
        @test prob.u0 == [70.0, 80.0]
    end

    onlylin = SCCNonlinearProblem((lin,), (Returns(nothing),), p, true)
    @test onlylin.u0 === nothing
    homogeneous = [x, y]
    funs = [Returns(nothing), Returns(nothing)]
    @test (@inferred SCCNonlinearProblem(homogeneous, funs, p, Val(true))).u0 == [7.0, 8.0]
end

@testset "SCCNonlinearProblem remake refreshes aliased guess-less blocks" begin
    p = [2.0]
    f = SciMLBase.SymbolicLinearInterface(;
        update_Ab = nothing, sys = SCCRefreshSys(SymbolCache([:l], [:p])),
        observed = nothing, metadata = nothing
    )
    lin = LinearProblem([1.0;;], [2.0], p; f)
    nl = nonlinear_block([1.0], p)
    @testset "$(typeof(blocks).name.name) of $(length(blocks))" for blocks in (
            (lin,), (lin, nl), (nl, lin), [lin], [lin, nl], [nl, lin],
        )
        prob = SCCNonlinearProblem(blocks, const_funs(blocks), p, true)
        newp = [5.0]
        remade = remake(prob; p = newp)
        @test remade.p === newp
        @test all(block -> block.p === newp, remade.probs)
        @test only(b.b for b in remade.probs if b isa LinearProblem) == [5.0]
        @test lin.b == [2.0]

        unaliased = SCCNonlinearProblem(blocks, const_funs(blocks), p, false)
        guesses = Float64[7.0 for b in blocks if b isa NonlinearProblem]
        remade = remake(unaliased; u0 = guesses)
        @test only(b for b in remade.probs if b isa LinearProblem) === lin
    end
end

@testset "SteadyStateProblem lowered_problem" begin
    ode_f = ODEFunction((du, u, p, t) -> (du .= -u .+ p))
    u0 = [1.0, 2.0]
    p = [3.0, 4.0]

    @testset "defaults to nothing and wraps f" begin
        prob = SteadyStateProblem(ode_f, u0, p)
        @test prob.lowered_problem === nothing
        nlprob = @inferred NonlinearProblem(prob)
        @test nlprob isa NonlinearProblem
        @test nlprob.u0 == u0
        @test nlprob.p == p
    end

    @testset "stored problem is used verbatim" begin
        lowered = NonlinearProblem((du, u, p) -> (du .= u .- p), u0, p)
        prob = SteadyStateProblem(ode_f, u0, p; lowered_problem = lowered)
        @test prob.lowered_problem === lowered
        @test NonlinearProblem(prob) === lowered

        # a `LinearProblem` lowering is not an `AbstractNonlinearProblem`, but
        # is still returned verbatim
        linlowered = LinearProblem([2.0 0.0; 0.0 4.0], [1.0, 1.0])
        lprob = SteadyStateProblem(ode_f, u0, p; lowered_problem = linlowered)
        @test NonlinearProblem(lprob) === linlowered
    end

    @testset "callable is materialized against the current problem" begin
        lowered_calls = Ref(0)
        lowered = prob -> begin
            lowered_calls[] += 1
            return NonlinearProblem((du, u, p) -> (du .= u .- p), prob.u0, prob.p)
        end
        prob = SteadyStateProblem(ode_f, u0, p; lowered_problem = lowered)
        nlprob = NonlinearProblem(prob)
        @test nlprob isa NonlinearProblem
        @test nlprob.u0 == u0
        @test nlprob.p == p
        @test lowered_calls[] == 1

        # `remake` carries the builder, so the materialization sees the new
        # operating point rather than the construction-time one.
        prob2 = remake(prob; u0 = [5.0, 6.0], p = [7.0, 8.0])
        @test prob2.lowered_problem === lowered
        nlprob2 = NonlinearProblem(prob2)
        @test nlprob2.u0 == [5.0, 6.0]
        @test nlprob2.p == [7.0, 8.0]
    end

    @testset "remake can replace or clear the lowering" begin
        lowered = NonlinearProblem((du, u, p) -> (du .= u .- p), u0, p)
        prob = SteadyStateProblem(ode_f, u0, p; lowered_problem = lowered)
        @test remake(prob; lowered_problem = nothing).lowered_problem === nothing
        other = NonlinearProblem((du, u, p) -> (du .= u), u0, p)
        @test remake(prob; lowered_problem = other).lowered_problem === other
        # a stored problem is carried verbatim
        @test remake(prob; u0 = [9.0, 9.0]).lowered_problem === lowered
    end
end

@testset "AutoRespecialize specialization marker" begin
    @test SciMLBase.AutoDePSpecialize === SciMLBase.AutoRespecialize

    struct DePParams
        k::Float64
    end
    f_dep!(du, u, p, t) = (du[1] = -p.k * u[1]; nothing)

    prob = ODEProblem{true, SciMLBase.AutoRespecialize}(
        f_dep!, [1.0], (0.0, 1.0), DePParams(0.5)
    )
    @test prob isa ODEProblem
    @test prob.f isa ODEFunction{true, SciMLBase.AutoRespecialize}
    @test SciMLBase.specialization(prob.f) === SciMLBase.AutoRespecialize
    # The marker alone performs no wrapping or packing in SciMLBase: fields stay
    # concretely typed like FullSpecialize/AutoSpecialize construction, and p is
    # the user's struct until a solver path installs an opaque-parameter wrapper.
    @test prob.f.f === f_dep!
    @test prob.p === DePParams(0.5)
    du = [0.0]
    prob.f(du, [2.0], prob.p, 0.0)
    @test du[1] ≈ -1.0

    # Available for other function families, e.g. nonlinear problems.
    f_nl!(res, u, p) = (res[1] = u[1] - p.k; nothing)
    nlfun = NonlinearFunction{true, SciMLBase.AutoRespecialize}(f_nl!)
    @test SciMLBase.specialization(nlfun) === SciMLBase.AutoRespecialize

    # unwrapped_f reconstruction keeps the marker
    uf = SciMLBase.unwrapped_f(prob.f)
    @test SciMLBase.specialization(uf) === SciMLBase.AutoRespecialize
end

@testset "SDEProblem specialization" begin
    f!(du, u, p, t) = (du .= p .* u; nothing)
    g!(du, u, p, t) = (du .= p .* u; nothing)
    f(u, p, t) = p .* u
    g(u, p, t) = p .* u

    for (iip, drift, diffusion) in ((true, f!, g!), (false, f, g))
        for specialization in (
                SciMLBase.FullSpecialize,
                SciMLBase.NoSpecialize,
                SciMLBase.AutoSpecialize,
                SciMLBase.FunctionWrapperSpecialize,
                SciMLBase.AutoDespecialize,
                SciMLBase.AutoRespecialize,
            )
            prob = SDEProblem{iip, specialization}(
                drift, diffusion, [1.0], (0.0, 1.0), [0.1]
            )
            @test SciMLBase.specialization(prob.f) === specialization
        end
    end
end

@testset "Nonlinear preconditioning keywords are accepted solver options" begin
    for kw in (:precondition, :postcondition)
        @test kw in SciMLBase.allowedkeywords
    end
    # They are ordinary solve keywords, so they ride along on the problem's `kwargs`
    # and are merged into the solve call like any other option.
    G = (fu, u, p) -> asinh.(fu)
    H = (up, uprev, p) -> up
    prob = NonlinearProblem(
        (u, p) -> u .^ 2 .- p, [1.0], 2.0; precondition = G, postcondition = H
    )
    @test prob.kwargs[:precondition] === G
    @test prob.kwargs[:postcondition] === H
    @test SciMLBase.checkkwargs(SciMLBase.KeywordArgError; prob.kwargs...) === nothing
    prob2 = remake(prob; p = 3.0)
    @test prob2.kwargs[:precondition] === G
    @test prob2.kwargs[:postcondition] === H
end

@testset "Split and dynamical constructors follow iip" begin
    f1(u, p, t) = -u
    f1(du, u, p, t) = (du .= -u; nothing)
    f2(u, p, t) = 0.5u
    g(u, p, t) = 0.1u
    u = [1.0]

    @test !isinplace(SplitFunction{false}(f1, f2).f1)
    sf = SplitSDEFunction{false}(f1, f2, g)
    @test !isinplace(sf.f1)
    @test sf(u, nothing, 0.0) == [-0.5]

    kw = (;
        mass_matrix = nothing, _func_cache = nothing, analytic = nothing, tgrad = nothing,
        jac = nothing, jvp = :jvp, vjp = :vjp, jac_prototype = :jac_prototype,
        sparsity = :sparsity, Wfact = nothing, Wfact_t = nothing, paramjac = nothing,
        observed = nothing, colorvec = nothing, sys = nothing,
    )
    sf = SplitSDEFunction(; f1 = (u, p, t) -> -u, f2, g, kw...)
    df = DynamicalSDEFunction(; f1 = (v, u, p, t) -> -u, f2 = (v, u, p, t) -> v, g, kw...)
    @test sf isa SplitSDEFunction{false, SciMLBase.FullSpecialize}
    @test df isa DynamicalSDEFunction{false, SciMLBase.FullSpecialize}
    @test sf(u, nothing, 0.0) == [-0.5]
    @test !isinplace(df.f1)
    for fn in (sf, df), name in (:jvp, :vjp, :jac_prototype, :sparsity)
        @test getfield(fn, name) === name
    end

    @test SplitFunction{false}(SplitFunction(f2, f2), f2) isa SplitFunction{false}
    fv(u, p, t, args...) = -2u
    prob = SplitODEProblem(fv, f2, [2.0], (0.0, 1.0))
    @test !isinplace(prob)
    @test prob.f([2.0], nothing, 0.0) == [-3.0]

    g!(du, u, p, t) = (du .= 0.1u; nothing)
    sf1 = SDEFunction{false}(f1, g)
    sf2 = SDEFunction{false}(f2, g)
    df1 = SDEFunction{false}((v, u, p, t) -> -u, g)
    df2 = SDEFunction{false}((v, u, p, t) -> v, g)
    tspan = (0.0, 1.0)
    @test SplitSDEProblem(sf1, sf2, g, u, tspan) isa SDEProblem
    @test DynamicalSDEProblem(df1, df2, g, u, u, tspan) isa SDEProblem
    for build in (
            () -> SplitSDEProblem(sf1, sf2, g!, u, tspan),
            () -> DynamicalSDEProblem(df1, df2, g!, u, u, tspan),
            () -> SplitSDEFunction(; f1 = sf1, f2 = sf2, g = g!, kw...),
            () -> DynamicalSDEFunction(; f1 = df1, f2 = df2, g = g!, kw...),
        )
        @test_throws SciMLBase.NonconformingFunctionsError build()
    end
end
