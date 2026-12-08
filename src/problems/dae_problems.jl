"""
$(TYPEDEF)

Marker for the standard fully implicit DAE problem representation.

`StandardDAEProblem()` is the default `problem_type` metadata stored by
`DAEProblem` when a problem is represented directly as `0 = f(du, u, p, t)`.

Users normally do not need to construct this marker directly. Solver
implementations may test `problem_type(prob) isa StandardDAEProblem` when they
need behavior specific to the standard DAE layout; generic DAE code should
prefer the [`AbstractDAEProblem`](@ref) interface and problem traits.
"""
struct StandardDAEProblem end

"""

Defines an implicit ordinary differential equation (ODE) or
differential-algebraic equation (DAE) problem.
Documentation Page: <https://docs.sciml.ai/DiffEqDocs/stable/types/dae_types/>

## Mathematical Specification of an DAE Problem

To define a DAE Problem, you simply need to give the function ``f`` and the initial
condition ``u_0`` which define an ODE:

```math
0 = f(du,u,p,t)
```

`f` should be specified as `f(du,u,p,t)` (or in-place as `f(resid,du,u,p,t)`).
Note that we are not limited to numbers or vectors for `u₀`; one is allowed to
provide `u₀` as arbitrary matrices / higher dimension tensors as well.

## Problem Type

### Constructors

- `DAEProblem(f::DAEFunction,du0,u0,tspan,p=NullParameters();kwargs...)`
- `DAEProblem{isinplace,specialize}(f,du0,u0,tspan,p=NullParameters();kwargs...)` :
  Defines the DAE with the specified functions. `isinplace` optionally sets whether
  the function is inplace or not. This is determined automatically, but not inferred.
  `specialize` optionally controls the specialization level. See the specialization
  levels section of the documentation for more details. The default is `AutoSpecialize`.

For more details on the in-place and specialization controls, see the ODEFunction
documentation.

Parameters are optional, and if not given, then a `NullParameters()` singleton
will be used which will throw nice errors if you try to index non-existent
parameters. Any extra keyword arguments are passed on to the solvers. For example,
if you set a `callback` in the problem, then that `callback` will be added in
every solve call.

For specifying Jacobians and mass matrices, see the
[SciMLFunctions interface](https://docs.sciml.ai/SciMLBase/stable/interfaces/SciMLFunctions/)
page.

### Fields

* `f`: The function in the ODE.
* `du0`: The initial condition for the derivative.
* `u0`: The initial condition.
* `tspan`: The timespan for the problem.
* `differential_vars`: A logical array which declares which variables are the
  differential (non-algebraic) vars (i.e. `du'` is in the equations for this
  variable). Defaults to nothing. Some solvers may require this be set if an
  initial condition needs to be determined.
* `p`: The parameters for the problem. Defaults to `NullParameters`
* `kwargs`: The keyword arguments passed onto the solves.

## Example Problems

Examples problems can be found in [DiffEqProblemLibrary.jl](https://github.com/SciML/DiffEqProblemLibrary.jl).

To use a sample problem, such as `prob_dae_resrob`, you can do something like:

```julia
#] add DAEProblemLibrary
using DAEProblemLibrary
prob = DAEProblemLibrary.prob_dae_resrob
sol = solve(prob, IDA())
```
"""
struct DAEProblem{uType, duType, tType, isinplace, P, F, K, D, PT} <:
    AbstractDAEProblem{uType, duType, tType, isinplace}
    f::F
    du0::duType
    u0::uType
    tspan::tType
    p::P
    kwargs::K
    differential_vars::D
    """An internal argument for storing traits about the solving process."""
    problem_type::PT
    @add_kwonly function DAEProblem{iip}(
            f::AbstractDAEFunction{iip},
            du0, u0, tspan, p = NullParameters(),
            problem_type = StandardDAEProblem();
            differential_vars = nothing,
            kwargs...
        ) where {iip}
        _u0 = prepare_initial_state(u0)
        _du0 = prepare_initial_state(du0)
        if !isnothing(_u0)
            # Defend against external solvers like Sundials breaking on non-uniform input dimensions.
            size(_du0) == size(_u0) ||
                throw(ArgumentError("Sizes of u0 and du0 must be the same."))
            if !isnothing(differential_vars)
                size(_u0) == size(differential_vars) ||
                    throw(ArgumentError("Sizes of u0 and differential_vars must be the same."))
            end
        end
        _tspan = promote_tspan(tspan)
        warn_paramtype(p)
        new{
            typeof(_u0), typeof(_du0), typeof(_tspan),
            isinplace(f), typeof(p),
            typeof(f), typeof(kwargs),
            typeof(differential_vars), typeof(problem_type),
        }(
            f, _du0, _u0, _tspan, p,
            kwargs, differential_vars, problem_type
        )
    end

    function DAEProblem{iip}(
            f, du0, u0, tspan, p = NullParameters(),
            problem_type = StandardDAEProblem(); kwargs...
        ) where {iip}
        return DAEProblem(
            DAEFunction{iip, DEFAULT_SPECIALIZATION}(f), du0, u0, tspan, p,
            problem_type; kwargs...
        )
    end

    @add_kwonly function DAEProblem{iip, specialize}(
            f, du0, u0, tspan, p = NullParameters(),
            problem_type = StandardDAEProblem();
            kwargs...
        ) where {iip, specialize}
        return DAEProblem{iip}(
            DAEFunction{iip, specialize}(f), du0, u0, tspan, p, problem_type; kwargs...
        )
    end
end

function DAEProblem(
        f::AbstractDAEFunction, du0, u0, tspan, p = NullParameters(),
        problem_type = StandardDAEProblem(); kwargs...
    )
    return DAEProblem{isinplace(f)}(f, du0, u0, tspan, p, problem_type; kwargs...)
end

function DAEProblem(
        f, du0, u0, tspan, p = NullParameters(),
        problem_type = StandardDAEProblem(); kwargs...
    )
    return DAEProblem(DAEFunction(f), du0, u0, tspan, p, problem_type; kwargs...)
end

function ConstructionBase.constructorof(::Type{P}) where {P <: DAEProblem}
    return function ctor(f, du0, u0, tspan, p, kw, dv, pt)
        iip = isinplace(f)
        return DAEProblem{iip}(f, du0, u0, tspan, p, pt; differential_vars = dv, kw...)
    end
end

"""
    DAEAliasSpecifier(;
        alias_p = nothing, alias_f = nothing, alias_u0 = nothing,
        alias_du0 = nothing, alias_tstops = nothing, alias = nothing
    )

Control which `DAEProblem` inputs and solver option arrays may be aliased.

`alias_u0` controls the initial state, `alias_du0` controls the initial
derivative array, `alias_p` controls the parameter object, `alias_f` controls
the DAE function object, and `alias_tstops` controls the `tstops` vector. A
value of `nothing` delegates to the solver default. Set `alias = true` or
`alias = false` to apply the same policy to all fields.

### Keywords

* `alias_p::Union{Bool, Nothing}`: alias the parameter object.
* `alias_f::Union{Bool, Nothing}`: alias the DAE function object.
* `alias_u0::Union{Bool, Nothing}`: alias the `u0` array.
* `alias_du0::Union{Bool, Nothing}`: alias the `du0` array.
* `alias_tstops::Union{Bool, Nothing}`: alias the `tstops` array.
* `alias::Union{Bool, Nothing}`: set every field of the `DAEAliasSpecifier`.
"""
struct DAEAliasSpecifier{P, F, U0, DU0, TS} <: AbstractAliasSpecifier
    alias_p::Union{Bool, Nothing}
    alias_f::Union{Bool, Nothing}
    alias_u0::Union{Bool, Nothing}
    alias_du0::Union{Bool, Nothing}
    alias_tstops::Union{Bool, Nothing}

    function DAEAliasSpecifier(;
            alias_p = nothing, alias_f = nothing, alias_u0 = nothing,
            alias_du0 = nothing, alias_tstops = nothing, alias = nothing
        )
        return if alias == true
            new{true, true, true, true, true}(true, true, true, true, true)
        elseif alias == false
            new{false, false, false, false, false}(false, false, false, false, false)
        elseif isnothing(alias)
            flags = _alias_flags(alias_p, alias_f, alias_u0, alias_du0, alias_tstops)
            new{flags...}(flags...)
        end
    end
end

function Base.getproperty(
        ::DAEAliasSpecifier{P, F, U0, DU0, TS}, s::Symbol
    ) where {P, F, U0, DU0, TS}
    s === :alias_p && return P
    s === :alias_f && return F
    s === :alias_u0 && return U0
    s === :alias_du0 && return DU0
    s === :alias_tstops && return TS
    throw(ArgumentError("DAEAliasSpecifier has no field $s"))
end
Base.propertynames(::DAEAliasSpecifier) =
    (:alias_p, :alias_f, :alias_u0, :alias_du0, :alias_tstops)
