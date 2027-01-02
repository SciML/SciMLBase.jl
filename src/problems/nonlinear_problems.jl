"""
$(TYPEDEF)

Marker for standard nonlinear problem layouts.

`StandardNonlinearProblem()` is the default `problem_type` metadata for
nonlinear problems represented directly by a residual function and either an
initial guess or an interval. Solver code may inspect this marker through
[`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits)
when it needs to distinguish the standard residual layout
from specialized nonlinear problem encodings, while generic nonlinear code should rely on the
`AbstractNonlinearProblem` fields and traits instead.
"""
struct StandardNonlinearProblem end

"""

Defines an interval nonlinear system problem.
Documentation Page: <https://docs.sciml.ai/NonlinearSolve/stable/basics/nonlinear_problem/>

## Mathematical Specification of an Interval Nonlinear Problem

To define a Nonlinear Problem, you simply need to give the function ``f``
which defines the nonlinear system:

```math
f(t,p) = u = 0
```

along with an interval `tspan`, ``t ∈ [t_0,t_f]``, within which the root should be found.
`f` should be specified as `f(t,p)` (or in-place as `f(u,t,p)`), and `tspan` should be a
`Tuple{T,T} where T <: Number`.

!!! note

    The output value `u` is not required to be a scalar. When `u` is an `AbstractArray`, the
    problem is a simultaneous interval nonlinear problem where the solvers are made to give
    the first `t` for which any of the `u` hit zero. Currently, none of the solvers support
    this mode.

## Problem Type

### Constructors

```julia
IntervalNonlinearProblem(f::NonlinearFunction, tspan, p = NullParameters(); kwargs...)
IntervalNonlinearProblem{isinplace}(f, tspan, p = NullParameters(); kwargs...)
```

`isinplace` optionally sets whether the function is in-place or not. This is
determined automatically, but not inferred.

Parameters are optional, and if not given, then a `NullParameters()` singleton
will be used, which will throw nice errors if you try to index non-existent
parameters. Any extra keyword arguments are passed on to the solvers. For example,
if you set a `callback` in the problem, then that `callback` will be added in
every solve call.

### Fields

* `f`: The function in the problem.
* `tspan`: The interval in which the root is to be found.
* `p`: The parameters for the problem. Defaults to `NullParameters`.
* `kwargs`: The keyword arguments passed on to the solvers.
"""
struct IntervalNonlinearProblem{isinplace, tType, P, F, K, PT} <:
    AbstractIntervalNonlinearProblem{nothing, isinplace}
    f::F
    tspan::tType
    p::P
    problem_type::PT
    kwargs::K
    @add_kwonly function IntervalNonlinearProblem{iip}(
            f::AbstractIntervalNonlinearFunction{
                iip,
            },
            tspan,
            p = NullParameters(),
            problem_type = StandardNonlinearProblem();
            kwargs...
        ) where {iip}
        warn_paramtype(p)
        new{
            iip, typeof(tspan), typeof(p), typeof(f),
            typeof(kwargs), typeof(problem_type),
        }(
            f,
            tspan,
            p,
            problem_type,
            kwargs
        )
    end

    """
    $(SIGNATURES)

    Define a steady state problem using the given function.
    `isinplace` optionally sets whether the function is inplace or not.
    This is determined automatically, but not inferred.
    """
    function IntervalNonlinearProblem{iip}(f, tspan, p = NullParameters()) where {iip}
        return IntervalNonlinearProblem{iip}(IntervalNonlinearFunction{iip}(f), tspan, p)
    end
end

"""
$(SIGNATURES)

Define a nonlinear problem using an instance of
[`IntervalNonlinearFunction`](@ref IntervalNonlinearFunction).
"""
function IntervalNonlinearProblem(
        f::AbstractIntervalNonlinearFunction, tspan,
        p = NullParameters(); kwargs...
    )
    return IntervalNonlinearProblem{isinplace(f)}(f, tspan, p; kwargs...)
end

function IntervalNonlinearProblem(f, tspan, p = NullParameters(); kwargs...)
    return IntervalNonlinearProblem(IntervalNonlinearFunction(f), tspan, p; kwargs...)
end

"""

Defines a nonlinear system problem.
Documentation Page: <https://docs.sciml.ai/NonlinearSolve/stable/basics/nonlinear_problem/>

## Mathematical Specification of a Nonlinear Problem

To define a Nonlinear Problem, you simply need to give the function ``f``
which defines the nonlinear system:

```math
f(u,p) = 0
```

and an initial guess ``u₀`` of where `f(u, p) = 0`. `f` should be specified as `f(u, p)`
(or in-place as `f(du, u, p)`), and `u₀` should be an AbstractArray (or number)
whose geometry matches the desired geometry of `u`. Note that we are not limited
to numbers or vectors for `u₀`; one is allowed to provide `u₀` as arbitrary
matrices / higher-dimension tensors as well.

## Problem Type

### Constructors

```julia
NonlinearProblem(f::NonlinearFunction, u0, p = NullParameters(); kwargs...)
NonlinearProblem{isinplace}(f, u0, p = NullParameters(); kwargs...)
```

`isinplace` optionally sets whether the function is in-place or not. This is
determined automatically, but not inferred.

Parameters are optional, and if not given, then a `NullParameters()` singleton
will be used, which will throw nice errors if you try to index non-existent
parameters. Any extra keyword arguments are passed on to the solvers. For example,
if you set a `callback` in the problem, then that `callback` will be added in
every solve call.

For specifying Jacobians and mass matrices, see the
nonlinear function types page of the SciMLBase interface documentation.

### Fields

* `f`: The function in the problem.
* `u0`: The initial guess for the root.
* `p`: The parameters for the problem. Defaults to `NullParameters`.
* `lb`: Lower bounds for the solution. Defaults to `nothing`.
* `ub`: Upper bounds for the solution. Defaults to `nothing`.
* `kwargs`: The keyword arguments passed on to the solvers.
"""
mutable struct NonlinearProblem{uType, isinplace, P, F, K, PT, LB, UB} <:
    AbstractNonlinearProblem{uType, isinplace}
    f::F
    u0::uType
    p::P
    problem_type::PT
    lb::LB
    ub::UB
    kwargs::K
    @add_kwonly function NonlinearProblem{iip}(
            f::AbstractNonlinearFunction{iip}, u0,
            p = NullParameters(),
            problem_type = StandardNonlinearProblem();
            lb = nothing,
            ub = nothing,
            kwargs...
        ) where {iip}
        if haskey(kwargs, :p)
            error("`p` specified as a keyword argument `p = $(kwargs[:p])` to `NonlinearProblem`. This is not supported.")
        end
        warn_paramtype(p)
        new{
            typeof(u0), iip, typeof(p), typeof(f),
            typeof(kwargs), typeof(problem_type), typeof(lb), typeof(ub),
        }(
            f,
            u0,
            p,
            problem_type,
            lb,
            ub,
            kwargs
        )
    end

    """
    $(SIGNATURES)

    Define a steady state problem using the given function.
    `isinplace` optionally sets whether the function is inplace or not.
    This is determined automatically, but not inferred.
    """
    function NonlinearProblem{iip}(f, u0, p = NullParameters(); kwargs...) where {iip}
        return NonlinearProblem{iip}(NonlinearFunction{iip}(f), u0, p; kwargs...)
    end
end

"""
$(SIGNATURES)

Define a nonlinear problem using an instance of
[`AbstractNonlinearFunction`](@ref AbstractNonlinearFunction).
"""
function NonlinearProblem(f::AbstractNonlinearFunction, u0, p = NullParameters(); kwargs...)
    return NonlinearProblem{isinplace(f)}(f, u0, p; kwargs...)
end

function NonlinearProblem(f, u0, p = NullParameters(); kwargs...)
    return NonlinearProblem(NonlinearFunction(f), u0, p; kwargs...)
end

"""
$(SIGNATURES)

Define a `NonlinearProblem` problem from `SteadyStateProblem`
"""
function NonlinearProblem(prob::AbstractNonlinearProblem)
    return NonlinearProblem{isinplace(prob)}(prob.f, prob.u0, prob.p)
end

"""
$(SIGNATURES)

Define the non-transient problem that a `SteadyStateProblem` lowers to. When the
problem carries a [`lowered_problem`](@ref SteadyStateProblem) (e.g. an
`SCCNonlinearProblem` stored by a symbolic frontend) it is used — a stored
problem verbatim, a stored callable evaluated on `prob` — otherwise the ODE
residual `f` is wrapped directly.
"""
function NonlinearProblem(prob::SteadyStateProblem)
    lp = prob.lowered_problem
    lp === nothing && return NonlinearProblem{isinplace(prob)}(prob.f, prob.u0, prob.p)
    return lp isa Callable ? lp(prob) : lp
end

"""
$(SIGNATURES)

Define a nonlinear problem using an instance of
[`AbstractODEFunction`](@ref AbstractODEFunction). Note that
this is interpreted in the form of the steady state problem, i.e.
find the ODE's solution at time ``t = ∞``.
"""
function NonlinearProblem(f::AbstractODEFunction, u0, p = NullParameters(); kwargs...)
    return NonlinearProblem{isinplace(f)}(f, u0, p; kwargs...)
end

function ConstructionBase.constructorof(::Type{P}) where {P <: NonlinearProblem}
    return function ctor(f, u0, p, pt, lb, ub, kw)
        if f isa AbstractNonlinearFunction
            iip = isinplace(f)
        else
            iip = isinplace(f, 4)
        end
        return NonlinearProblem{iip}(f, u0, p, pt; lb, ub, kw...)
    end
end

"""
$(SIGNATURES)

Define a nonlinear problem from a standard ODE problem. Note that
this is interpreted in the form of the steady state problem, i.e.
find the ODE's solution at time ``t = ∞``
"""
function NonlinearProblem(prob::AbstractODEProblem)
    return NonlinearProblem{isinplace(prob)}(prob.f, prob.u0, prob.p; prob.kwargs...)
end

function Base.setproperty!(prob::NonlinearProblem, s::Symbol, v)
    @warn "Mutation of NonlinearProblem detected. SciMLBase v2.0 has made NonlinearProblem temporarily mutable in order to allow for interfacing with EnzymeRules due to a current limitation in the rule system. This change is only intended to be temporary and NonlinearProblem will return to being a struct in a later non-breaking release. Do not rely on this behavior, use with caution."
    return Base.setfield!(prob, s, v)
end

function Base.setproperty!(prob::NonlinearProblem, s::Symbol, v, order::Symbol)
    @warn "Mutation of NonlinearProblem detected. SciMLBase v2.0 has made NonlinearProblem temporarily mutable in order to allow for interfacing with EnzymeRules due to a current limitation in the rule system. This change is only intended to be temporary and NonlinearProblem will return to being a struct in a later non-breaking release. Do not rely on this behavior, use with caution."
    return Base.setfield!(prob, s, v, order)
end

"""
Defines a nonlinear least squares problem.

## Mathematical Specification of a Nonlinear Least Squares Problem

To define a Nonlinear Problem, you simply need to give the function ``f`` which defines the
nonlinear system:

```math
\\min_x ‖ f(x, p) ‖
```

and an initial guess ``u_0`` for the minimization problem. ``f`` should be specified as
``f(u, p)`` (or in-place as ``f(du, u, p)``), and ``u_0`` should be an AbstractArray (or
number) whose geometry matches the desired geometry of ``u``. Note that we are not limited
to numbers or vectors for ``u_0``; one is allowed to provide ``u_0`` as arbitrary
matrices / higher-dimension tensors as well.

## Problem Type

### Constructors

```julia
NonlinearLeastSquaresProblem(f::NonlinearFunction, u0, p = NullParameters(); kwargs...)
NonlinearLeastSquaresProblem{isinplace}(f, u0, p = NullParameters(); kwargs...)
```

`isinplace` optionally sets whether the function is in-place or not. This is
determined automatically, but not inferred.

Parameters are optional, and if not given, then a `NullParameters()` singleton
will be used, which will throw nice errors if you try to index non-existent
parameters.

For specifying Jacobians and mass matrices, see the
nonlinear function types page of the SciMLBase interface documentation.

### Fields

* `f`: The function in the problem.
* `u0`: The initial guess for the solution.
* `p`: The parameters for the problem. Defaults to `NullParameters`.
* `lb`: Lower bounds for the solution. Defaults to `nothing`.
* `ub`: Upper bounds for the solution. Defaults to `nothing`.
* `kwargs`: The keyword arguments passed on to the solvers.
"""
struct NonlinearLeastSquaresProblem{uType, isinplace, P, F, K, LB, UB} <:
    AbstractNonlinearProblem{uType, isinplace}
    f::F
    u0::uType
    p::P
    lb::LB
    ub::UB
    kwargs::K

    @add_kwonly function NonlinearLeastSquaresProblem{iip}(
            f::AbstractNonlinearFunction{
                iip,
            }, u0,
            p = NullParameters();
            lb = nothing,
            ub = nothing,
            kwargs...
        ) where {iip}
        warn_paramtype(p)
        return new{
            typeof(u0), iip, typeof(p), typeof(f), typeof(kwargs),
            typeof(lb), typeof(ub),
        }(f, u0, p, lb, ub, kwargs)
    end

    function NonlinearLeastSquaresProblem{iip}(f, u0, p = NullParameters()) where {iip}
        return NonlinearLeastSquaresProblem{iip}(NonlinearFunction{iip}(f), u0, p)
    end
end

"""
$(SIGNATURES)

Define a nonlinear least squares problem using an instance of
[`AbstractNonlinearFunction`](@ref AbstractNonlinearFunction).
"""
function NonlinearLeastSquaresProblem(
        f::AbstractNonlinearFunction, u0,
        p = NullParameters(); kwargs...
    )
    return NonlinearLeastSquaresProblem{isinplace(f)}(f, u0, p; kwargs...)
end

function NonlinearLeastSquaresProblem(f, u0, p = NullParameters(); kwargs...)
    return NonlinearLeastSquaresProblem(NonlinearFunction(f), u0, p; kwargs...)
end

function ConstructionBase.constructorof(::Type{P}) where {P <: NonlinearLeastSquaresProblem}
    return function ctor(f, u0, p, lb, ub, kw)
        if f isa AbstractNonlinearFunction
            iip = isinplace(f)
        else
            iip = isinplace(f, 4)
        end
        return NonlinearLeastSquaresProblem{iip}(f, u0, p; lb, ub, kw...)
    end
end

"""
    SCCNonlinearProblem(probs, explicitfuns!)

Defines an SCC-split nonlinear system to be solved iteratively.

## Mathematical Specification of an SCC-Split Nonlinear Problem

An SCC-Split Nonlinear Problem is a system of nonlinear equations

```math
f(u,p) = 0
```

with the special property that its Jacobian is in block-lower-triangular
form. In this form, the nonlinear problem can be decomposed into a system
of nonlinear systems.

```math
\\begin{align*}
f_1(u_1,p) &= 0 \\\\
f_2(u_2,u_1,p) &= 0 \\\\
f_3(u_3,u_2,u_1,p) &= 0 \\\\
& ⋮ \\\\
f_n(u_n,…,u_3,u_2,u_1,p) &= 0
\\end{align*}
```

Splitting the system in this form can have multiple advantages, including:

* Improved numerical stability and robustness of the solving process
* Improved performance due to using smaller Jacobians

The SCC-Split Nonlinear Problem is the ordered collection of nonlinear systems
to solve in order solve the system in the optimized split form.

## Representation

The representation of the `SCCNonlinearProblem` is via an ordered collection
of `NonlinearProblem`s, `probs`, with an attached explicit function for pre-processing
a cache. This can be interpreted as follows:

```math
\\begin{align*}
p_1 &= g_1(u,p) & f_1(u_1,p_1)         &= 0 \\\\
p_2 &= g_2(u,p) & f_2(u_2,u_1,p_2)     &= 0 \\\\
p_3 &= g_3(u,p) & f_3(u_3,u_2,u_1,p_3) &= 0 \\\\
& ⋮ \\\\
p_n &= g_n(u,p) & f_n(u_n,…,u_3,u_2,u_1,p_n) &= 0 \\\\
\\end{align*}
```

where ``g_i`` is `explicitfuns![i]`. In a computational sense, `explictfuns!`
is instead a mutating function `explictfuns![i](prob.probs[i],sols)` which
updates the values of prob.probs[i] using the previous solutions `sols[i-1]`
and below.

`prob.u0` returns `state_values(prob)`. There is no single residual function,
so `NonlinearProblem(prob)` and `ImmutableNonlinearProblem(prob)` throw an
`ArgumentError`; `remake(prob; ...)` returns an `SCCNonlinearProblem`.

## State layout

A block may have no initial guess, such as a `LinearProblem` without `u0`.
`prob.u0` is compact: it concatenates the guesses of the blocks which have one, in
block order, and is `nothing` if no block does.

State indices, whether symbolic or integer, number the unknowns of every block in
block order. This is the order of the index provider `sys` and of a solution's `u`.
`prob[sym]`, `setsym`, `setsym_oop` and symbolic `u0` maps in `remake` translate
these indices to the compact state. A variable of a block without a guess reads as
`nothing`, and assigning it a value throws an `ArgumentError`. Build accessors for
observed expressions from the problem, as in `getsym(prob, expr)`: an accessor built
from `sys` alone is given the compact state without translation.

!!! warning
    For the purposes of differentiation, it's assumed that `explictfuns!` does
    not modify tunable parameters!

!!! warning
    While `explictfuns![i]` could in theory use `sols[i+1]` in its computation,
    these values will not be updated. It is thus the contract of the interface
    to not use those values except for as caches to be overridden.

!!! note
    prob.probs[i].p can be aliased with each other as a performance / memory
    optimization. If they are aliased before the construction of the `probs`
    the runtime guarantees the aliasing behavior is kept.

## Example

For the following nonlinear problem:

```julia
function f(du, u, p)
    du[1] = cos(u[2]) - u[1]
    du[2] = sin(u[1] + u[2]) + u[2]
    du[3] = 2u[4] + u[3] + 1.0
    du[4] = u[5]^2 + u[4]
    du[5] = u[3]^2 + u[5]
    du[6] = u[1] + u[2] + u[3] + u[4] + u[5] + 2.0u[6] + 2.5u[7] + 1.5u[8]
    du[7] = u[1] + u[2] + u[3] + 2.0u[4] + u[5] + 4.0u[6] - 1.5u[7] + 1.5u[8]
    du[8] = u[1] + 2.0u[2] + 3.0u[3] + 5.0u[4] + 6.0u[5] + u[6] - u[7] - u[8]
    return
end
prob = NonlinearProblem(f, zeros(8))
sol = solve(prob)
```

The split SCC form is:

```julia
cache = zeros(3)

function f1(du, u, cache)
    du[1] = cos(u[2]) - u[1]
    du[2] = sin(u[1] + u[2]) + u[2]
    return
end
explicitfun1(cache, sols) = nothing
prob1 = NonlinearProblem(NonlinearFunction{true, SciMLBase.NoSpecialize}(f1), zeros(2), cache)
sol1 = solve(prob1, NewtonRaphson())

function f2(du, u, cache)
    du[1] = 2u[2] + u[1] + 1.0
    du[2] = u[3]^2 + u[2]
    du[3] = u[1]^2 + u[3]
    return
end
explicitfun2(cache, sols) = nothing
prob2 = NonlinearProblem(NonlinearFunction{true, SciMLBase.NoSpecialize}(f2), zeros(3), cache)
sol2 = solve(prob2, NewtonRaphson())

function f3(du, u, cache)
    du[1] = cache[1] + 2.0u[1] + 2.5u[2] + 1.5u[3]
    du[2] = cache[2] + 4.0u[1] - 1.5u[2] + 1.5u[3]
    du[3] = cache[3] + + u[1] - u[2] - u[3]
    return
end
prob3 = NonlinearProblem(NonlinearFunction{true, SciMLBase.NoSpecialize}(f3), zeros(3), cache)
function explicitfun3(cache, sols)
    cache[1] = sols[1][1] + sols[1][2] + sols[2][1] + sols[2][2] + sols[2][3]
    cache[2] = sols[1][1] + sols[1][2] + sols[2][1] + 2.0sols[2][2] + sols[2][3]
    cache[3] = sols[1][1] + 2.0sols[1][2] + 3.0sols[2][1] + 5.0sols[2][2] + 6.0sols[2][3]
    return
end
explicitfun3(cache, [sol1, sol2])
sol3 = solve(prob3, NewtonRaphson())
manualscc = [sol1; sol2; sol3]

sccprob = SciMLBase.SCCNonlinearProblem(
    [prob1, prob2, prob3],
    SciMLBase.Void{Any}.([explicitfun1, explicitfun2, explicitfun3])
)
```

Note that this example aliases the parameters together for a memory-reduced representation.

## Problem Type

### Constructors

### Fields

* `probs`: the collection of problems to solve
* `explictfuns!`: the explicit functions for mutating the parameter set
"""
mutable struct SCCNonlinearProblem{
        uType, iip, P, E, F <: NonlinearFunction{iip},
        Par, Palias <: Union{Val{true}, Val{false}},
    } <:
    AbstractNonlinearProblem{uType, iip}
    probs::P
    explicitfuns!::E
    # NonlinearFunction with `f = Returns(nothing)`
    f::F
    p::Par
    parameters_alias::Palias

    function SCCNonlinearProblem{P, E, F, Par}(
            probs::P, funs::E, f::F, pobj::Par,
            alias::Palias
        ) where {P, E, F <: NonlinearFunction, Par, Palias}
        uType = typeof(_scc_state_values(probs))
        return new{uType, false, P, E, F, Par, Palias}(probs, funs, f, pobj, alias)
    end
end

_scc_empty_state(init) = similar(init, 0)
_scc_empty_state(init::SVector) = SVector{0, eltype(init)}()

_scc_vcat(u, v) = vcat(u, v)
_scc_vcat(u, ::Nothing) = u

function _scc_state_values(probs)
    init = state_values(first(probs))
    if init === nothing
        i = findfirst(prob -> state_values(prob) !== nothing, probs)
        i === nothing && return nothing
        init = state_values(probs[i])
    end
    return mapreduce(state_values, _scc_vcat, probs; init = _scc_empty_state(init))
end

function _scc_block_width(prob)
    u = state_values(prob)
    u === nothing || return length(u)
    return prob isa LinearProblem ? size(prob.A, 2) : 0
end

# The block holding full-system state index `idx`, and the index within that block
function _scc_locate_state(probs, idx::Integer)
    local_idx = idx
    for block in probs
        width = _scc_block_width(block)
        1 <= local_idx <= width && return block, local_idx
        local_idx -= width
    end
    throw(BoundsError(probs, idx))
end

# Checked before building a layout: that mutates, which reverse-mode AD of `remake`
# on a problem whose blocks all have guesses must not encounter.
_scc_all_guessed(probs) = all(prob -> state_values(prob) !== nothing, probs)

# `kept` lists the full-system state indices present in the compact state
function _scc_state_layout(probs)
    kept = Int[]
    n = 0
    for block in probs
        width = _scc_block_width(block)
        state_values(block) === nothing || append!(kept, (n + 1):(n + width))
        n += width
    end
    return (; kept, n)
end

_scc_is_compact(layout, u) = u !== nothing && length(u) == length(layout.kept) < layout.n

function _scc_full_state(layout, u, fillval)
    full = Vector{Union{typeof(fillval), eltype(u)}}(undef, layout.n)
    fill!(full, fillval)
    full[layout.kept] = u
    return full
end

# Drop the entries of a full-system state which have no place in the compact state
function _scc_compact_state(layout, u)
    (u !== nothing && length(layout.kept) < length(u) == layout.n) || return u
    compact = u[layout.kept]
    return u isa SVector ? SVector{length(compact)}(compact) : compact
end

function _scc_state_indices(indp, sym)
    if symbolic_type(sym) === NotSymbolic()
        sym isa Union{Tuple, AbstractArray} &&
            return mapreduce(s -> _scc_state_indices(indp, s), vcat, sym; init = Int[])
        return sym isa Integer ? Int[sym] : Int[]
    end
    if is_variable(indp, sym)
        idx = variable_index(indp, sym)
        return idx isa AbstractArray ? Int[idx...] : Int[idx]
    end
    symbolic_type(sym) === ArraySymbolic() && !is_parameter(indp, sym) &&
        return _scc_state_indices(indp, collect(sym))
    return Int[]
end

function _scc_missing_guess_error(sym)
    msg = "cannot set the initial guess of $sym: it belongs to a block of the " *
        "SCCNonlinearProblem which has no initial guess."
    throw(ArgumentError(msg))
end

function SCCNonlinearProblem(
        probs, explicitfuns!, parameter_object = nothing,
        parameters_alias::Union{Bool, Val{true}, Val{false}} = Val(false); kwargs...
    )
    f = NonlinearFunction{false}(Returns(nothing); kwargs...)
    if parameters_alias isa Bool
        parameters_alias = Val(parameters_alias)
    end
    return SCCNonlinearProblem{
        typeof(probs), typeof(explicitfuns!),
        typeof(f), typeof(parameter_object),
    }(
        probs, explicitfuns!, f, parameter_object, parameters_alias
    )
end

function Base.getproperty(prob::SCCNonlinearProblem, name::Symbol)
    if name === :u0
        return state_values(prob)
    elseif name == :explictfuns!
        return getfield(prob, :explicitfuns!)
    elseif name == :ps
        return ParameterIndexingProxy(prob)
    end
    return getfield(prob, name)
end

function SymbolicIndexingInterface.symbolic_container(prob::SCCNonlinearProblem)
    return prob.f
end
function SymbolicIndexingInterface.parameter_values(prob::SCCNonlinearProblem)
    return prob.p
end
function SymbolicIndexingInterface.state_values(prob::SCCNonlinearProblem{Nothing})
    return nothing
end
function SymbolicIndexingInterface.state_values(prob::SCCNonlinearProblem{T}) where {T}
    return _scc_state_values(prob.probs)::T
end

function SymbolicIndexingInterface.state_values(prob::SCCNonlinearProblem, idx::Integer)
    block, i = _scc_locate_state(prob.probs, idx)
    u = state_values(block)
    return u === nothing ? nothing : u[i]
end
function SymbolicIndexingInterface.state_values(
        prob::SCCNonlinearProblem, idxs::AbstractArray{<:Signed}
    )
    return map(idx -> state_values(prob, idx), idxs)
end

function SymbolicIndexingInterface.set_state!(prob::SCCNonlinearProblem, val, idx::Integer)
    block, i = _scc_locate_state(prob.probs, idx)
    state_values(block) === nothing || return set_state!(block, val, i)
    val === nothing || _scc_missing_guess_error("state index $idx")
    return nothing
end
function SymbolicIndexingInterface.set_state!(
        prob::SCCNonlinearProblem, vals, idxs::AbstractArray{<:Signed}
    )
    length(vals) == length(idxs) ||
        throw(DimensionMismatch("got $(length(vals)) values for $(length(idxs)) states"))
    foreach((val, idx) -> set_state!(prob, val, idx), vals, idxs)
    return nothing
end

# Observed functions index the full-system state
struct SCCObservedFunction{F, L}
    observed::F
    layout::L
end
function _scc_observed_state(o::SCCObservedFunction, u)
    return _scc_is_compact(o.layout, u) ? _scc_full_state(o.layout, u, nothing) : u
end
(o::SCCObservedFunction)(u, p) = o.observed(_scc_observed_state(o, u), p)
(o::SCCObservedFunction)(out, u, p) = o.observed(out, _scc_observed_state(o, u), p)

function SymbolicIndexingInterface.observed(prob::SCCNonlinearProblem, sym)
    obs = SymbolicIndexingInterface.observed(prob.f, sym)
    _scc_all_guessed(prob.probs) && return obs
    return SCCObservedFunction(obs, _scc_state_layout(prob.probs))
end

struct SCCOOPSetter{F, L}
    setter::F
    layout::L
    state_indices::Vector{Int}
end
function (s::SCCOOPSetter)(valp, val)
    u = state_values(valp)
    _scc_is_compact(s.layout, u) || return s.setter(valp, val)
    all(in(s.layout.kept), s.state_indices) ||
        _scc_missing_guess_error("state indices $(s.state_indices)")
    full = _scc_full_state(s.layout, u, zero(eltype(u)))
    newu, newp = s.setter(ProblemState(; u = full, p = parameter_values(valp)), val)
    return _scc_compact_state(s.layout, newu), newp
end

function SymbolicIndexingInterface.setsym_oop(prob::SCCNonlinearProblem, sym)
    setter = setsym_oop(prob.f, sym)
    _scc_all_guessed(prob.probs) && return setter
    layout = _scc_state_layout(prob.probs)
    return SCCOOPSetter(setter, layout, _scc_state_indices(prob.f, sym))
end

# Symbolic `u0` maps in `remake`. The same function remakes parameter buffers.
function SymbolicIndexingInterface.remake_buffer(
        prob::SCCNonlinearProblem, oldbuffer::AbstractArray, idxs, vals
    )
    if _scc_all_guessed(prob.probs) || !any(k -> is_variable(prob.f, k), idxs)
        return remake_buffer(prob.f, oldbuffer, idxs, vals)
    end
    layout = _scc_state_layout(prob.probs)
    _scc_is_compact(layout, oldbuffer) ||
        return remake_buffer(prob.f, oldbuffer, idxs, vals)
    syms = Any[]
    symvals = Any[]
    for (sym, val) in zip(idxs, vals)
        if all(in(layout.kept), _scc_state_indices(prob.f, sym))
            push!(syms, sym)
            push!(symvals, val)
        elseif !(val === nothing || val isa AbstractArray && all(isnothing, val))
            _scc_missing_guess_error(sym)
        end
    end
    isempty(syms) && return copy(oldbuffer)
    full = _scc_full_state(layout, oldbuffer, zero(eltype(oldbuffer)))
    return _scc_compact_state(layout, remake_buffer(prob.f, full, syms, symvals))
end

function SymbolicIndexingInterface.set_parameter!(prob::SCCNonlinearProblem, val, idx)
    if prob.p !== nothing
        set_parameter!(prob.p, val, idx)
        prob.parameters_alias === Val(true) && return
    end
    for scc in prob.probs
        is_parameter(scc, idx) || continue
        set_parameter!(scc, val, idx)
    end
    return
end

function Base.propertynames(prob::SCCNonlinearProblem, private::Bool = false)
    return (fieldnames(typeof(prob))..., :u0)
end

# The SCC's `f` is a placeholder holding only the symbolic system, so generic
# conversions that copy `prob.f`/`prob.u0` would build a problem with no equations.
function _scc_flat_conversion_error(target)
    msg = "an SCCNonlinearProblem cannot be converted to $target; " *
        "solve it directly or use its component problems."
    throw(ArgumentError(msg))
end

NonlinearProblem(::SCCNonlinearProblem) = _scc_flat_conversion_error("a NonlinearProblem")

"""
    NonlinearAliasSpecifier(;
        alias_p = nothing, alias_f = nothing, alias_u0 = nothing, alias = nothing
    )

Control which `NonlinearProblem` inputs a solver may alias.

`alias_u0` controls whether the initial guess may be stored by reference,
`alias_p` controls the parameter object, and `alias_f` controls the nonlinear
function wrapper. A value of `nothing` delegates to the solver default. Set
`alias = true` or `alias = false` to apply the same policy to all fields.

### Keywords

* `alias_p::Union{Bool, Nothing}`: alias the parameter object.
* `alias_f::Union{Bool, Nothing}`: alias the nonlinear function object.
* `alias_u0::Union{Bool, Nothing}`: alias the `u0` array.
* `alias::Union{Bool, Nothing}`: set every field of the `NonlinearAliasSpecifier`.
"""
struct NonlinearAliasSpecifier <: AbstractAliasSpecifier
    alias_p::Union{Bool, Nothing}
    alias_f::Union{Bool, Nothing}
    alias_u0::Union{Bool, Nothing}

    function NonlinearAliasSpecifier(;
            alias_p = nothing, alias_f = nothing, alias_u0 = nothing, alias = nothing
        )
        return if isnothing(alias)
            new(alias_p, alias_f, alias_u0)
        elseif alias
            new(true, true, true)
        elseif !alias
            new(false, false, false)
        end
    end
end

# Julia versions before 1.12 store the keyword names of a `kwargs...` splat in a
# `Tuple{Symbol, ...}` field of `Base.Pairs`, which is not `isbits`. Moving the names into
# the type keeps the storage a `Base.Pairs` with the same behavior.
struct StaticKwargNames{names} end

Base.length(::StaticKwargNames{names}) where {names} = length(names)
Base.axes(::StaticKwargNames{names}) where {names} = axes(names)
Base.eltype(::Type{<:StaticKwargNames}) = Symbol
function Base.iterate(::StaticKwargNames{names}, state...) where {names}
    return iterate(names, state...)
end
Base.last(::StaticKwargNames{names}) where {names} = last(names)
Base.Iterators.reverse(::StaticKwargNames{names}) where {names} = Iterators.reverse(names)
Base.keys(::Base.Pairs{Symbol, <:Any, StaticKwargNames{names}}) where {names} = names

isbits_kwargs(kwargs) = kwargs
function isbits_kwargs(
        kwargs::Base.Pairs{Symbol, V, <:Tuple{Symbol, Vararg{Symbol}}, <:NamedTuple{names}}
    ) where {V, names}
    return Base.Pairs{Symbol, V}(values(kwargs), StaticKwargNames{names}())
end

"""
$(TYPEDEF)

An immutable counterpart to [`NonlinearProblem`](@ref SciMLBase.NonlinearProblem) that
carries the same `f`, `u0`, `p`, `problem_type`, and `kwargs` data.

Because the struct and its fields are immutable, an `ImmutableNonlinearProblem` built
from `isbits` components is itself `isbits`. That makes it usable from contexts which
cannot allocate or mutate — most importantly inside GPU kernels, where solver packages
construct one per thread and hand it to a non-allocating nonlinear solver. Use
`NonlinearProblem` for ordinary host-side solves; reach for this type when the problem
must cross into a kernel or otherwise stay allocation-free.

Constructors mirror `NonlinearProblem`, and `remake` is supported.
"""
struct ImmutableNonlinearProblem{uType, iip, P, F, K, PT} <:
    AbstractNonlinearProblem{uType, iip}
    f::F
    u0::uType
    p::P
    problem_type::PT
    kwargs::K

    SciMLBase.@add_kwonly function ImmutableNonlinearProblem{iip}(
            f::AbstractNonlinearFunction{iip}, u0, p = NullParameters(),
            problem_type = StandardNonlinearProblem(); kwargs...
        ) where {iip}
        if haskey(kwargs, :p)
            error("`p` specified as a keyword argument `p = $(kwargs[:p])` to \
                   `NonlinearProblem`. This is not supported.")
        end
        SciMLBase.warn_paramtype(p)
        _kwargs = isbits_kwargs(kwargs)
        return new{
            typeof(u0), iip, typeof(p), typeof(f), typeof(_kwargs), typeof(problem_type),
        }(
            f, u0, p, problem_type, _kwargs
        )
    end

    """
    Define a steady state problem using the given function.
    `isinplace` optionally sets whether the function is inplace or not.
    This is determined automatically, but not inferred.
    """
    function ImmutableNonlinearProblem{iip}(
            f, u0, p = NullParameters(); kwargs...
        ) where {iip}
        return ImmutableNonlinearProblem{iip}(NonlinearFunction{iip}(f), u0, p; kwargs...)
    end
end

"""
Define a nonlinear problem using an instance of [`AbstractNonlinearFunction`](@ref).
"""
function ImmutableNonlinearProblem(
        f::AbstractNonlinearFunction, u0, p = NullParameters(); kwargs...
    )
    return ImmutableNonlinearProblem{SciMLBase.isinplace(f)}(f, u0, p; kwargs...)
end

function ImmutableNonlinearProblem(f, u0, p = NullParameters(); kwargs...)
    return ImmutableNonlinearProblem(NonlinearFunction(f), u0, p; kwargs...)
end

"""
Define a `ImmutableNonlinearProblem` problem from `SteadyStateProblem`.
"""
function ImmutableNonlinearProblem(prob::AbstractNonlinearProblem)
    return ImmutableNonlinearProblem{SciMLBase.isinplace(prob)}(prob.f, prob.u0, prob.p)
end

function ImmutableNonlinearProblem(::SCCNonlinearProblem)
    return _scc_flat_conversion_error("an ImmutableNonlinearProblem")
end

function Base.convert(
        ::Type{ImmutableNonlinearProblem}, prob::T
    ) where {T <: NonlinearProblem}
    return ImmutableNonlinearProblem{SciMLBase.isinplace(prob)}(
        prob.f, prob.u0, prob.p, prob.problem_type; prob.kwargs...
    )
end

"""

Defines a one-parameter homotopy nonlinear problem.
This is the embedding / natural-parameter continuation problem type. It is unrelated to
`HomotopyNonlinearFunction`, which supports polynomial homotopy continuation
(e.g. via HomotopyContinuation.jl).

## Mathematical Specification of a Homotopy Problem

To define a Homotopy Problem, you give the residual function ``f``

```math
0 = f(u, p, λ)
```

where ``λ ∈ \\texttt{λspan}`` is the scalar continuation parameter, passed to
`f` as a separate trailing argument after the parameters `p`. A continuation solver
sweeps ``λ`` from `λspan[1]` to `λspan[2]`, warm-starting each step from the
previous solution; the target system is the one at `λspan[2]`.

## Problem Type

### Constructors

```julia
HomotopyProblem(f::NonlinearFunction, u0, p = NullParameters(); λspan = (0.0, 1.0), kwargs...)
HomotopyProblem{isinplace}(f, u0, p = NullParameters(); λspan = (0.0, 1.0), kwargs...)
```

`isinplace` optionally sets whether the function is in-place or not. This is
determined automatically, but not inferred. The residual follows the time-dependent
argument convention with ``λ`` in place of `t`:

- out-of-place: `f(u, p, λ)`
- in-place: `f(du, u, p, λ)`

### Fields

* `f`: The residual function, called as `f(u, p, λ)` (or `f(du, u, p, λ)` in-place).
  Optional derivative fields of the wrapped `NonlinearFunction` (`jac`, `jac_prototype`,
  `sparsity`, `colorvec`, ...), if provided, must follow the same λ-extended argument
  convention, e.g. `jac(u, p, λ)` (or `jac(J, u, p, λ)` in-place); they are consumed by
  NonlinearSolve.jl's continuation solvers. Pass `lambda_extended = true` to the
  `NonlinearFunction` constructor so that `jac`, `jvp`, and `vjp` are validated against
  the λ-extended arities instead of the standard nonlinear ones.
* `u0`: The initial guess (a solution of the simplified system at `λspan[1]`).
* `p`: The parameters, passed through to `f` unchanged; ``λ`` is not part of `p`.
* `λspan`: the `(start, stop)` continuation interval; the target system is at `stop`.
* `kwargs`: The keyword arguments passed on to the solvers.
"""
struct HomotopyProblem{uType, isinplace, P, F, K, S} <:
    AbstractNonlinearProblem{uType, isinplace}
    f::F
    u0::uType
    p::P
    λspan::S
    kwargs::K

    @add_kwonly function HomotopyProblem{iip}(
            f::AbstractNonlinearFunction{iip}, u0, p = NullParameters();
            λspan = (0.0, 1.0), kwargs...
        ) where {iip}
        if haskey(kwargs, :p)
            error(
                "`p` specified as a keyword argument `p = $(kwargs[:p])` to " *
                    "`HomotopyProblem`. This is not supported. Pass `p` as the third " *
                    "positional argument instead."
            )
        end
        warn_paramtype(p)
        new{typeof(u0), iip, typeof(p), typeof(f), typeof(kwargs), typeof(λspan)}(
            f, u0, p, λspan, kwargs
        )
    end

    function HomotopyProblem{iip}(f, u0, p = NullParameters(); kwargs...) where {iip}
        return HomotopyProblem{iip}(NonlinearFunction{iip}(f), u0, p; kwargs...)
    end
end

function HomotopyProblem(f::AbstractNonlinearFunction, u0, p = NullParameters(); kwargs...)
    return HomotopyProblem{isinplace(f)}(f, u0, p; kwargs...)
end

function HomotopyProblem(f, u0, p = NullParameters(); kwargs...)
    # The residual takes λ as a trailing argument (like `t` for ODEs), so in-place
    # detection follows the 4-argument convention: f(du, u, p, λ) is in-place.
    iip = isinplace(f, 4)
    return HomotopyProblem(NonlinearFunction{iip}(f), u0, p; kwargs...)
end

function ConstructionBase.constructorof(::Type{P}) where {P <: HomotopyProblem}
    return function ctor(f, u0, p, λspan, kw)
        if f isa AbstractNonlinearFunction
            iip = isinplace(f)
        else
            iip = isinplace(f, 4)
        end
        return HomotopyProblem{iip}(f, u0, p; λspan, kw...)
    end
end
