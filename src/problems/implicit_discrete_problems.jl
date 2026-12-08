"""

Defines a discrete dynamical system problem.
Documentation Page: <https://docs.sciml.ai/DiffEqDocs/stable/types/discrete_types/>

## Mathematical Specification of a ImplicitDiscrete Problem

To define an ImplicitDiscrete Problem, you simply need to give the function ``f`` and the initial
condition ``u_0`` which define a function map:

```math
f(u_{n+1}, u_n, p, t_{n+1}, \\text{integ}) = 0
```

`f` should be specified as `f(un,p,t)` (or in-place as `f(unp1,un,p,t)`), and
`u_0` should be an AbstractArray (or number) whose geometry matches the desired
geometry of `u`.  Note that we are not limited to numbers or vectors for `u₀`;
one is allowed to provide `u₀` as arbitrary matrices / higher dimension tensors
as well. ``u_{n+1}`` only depends on the previous iteration ``u_{n}`` and
``t_{n+1}``. The default ``t_{n+1}`` is chosen adaptively, and when ``dt`` is
specified, we have ``t_n = t_0 + n*dt``. `integ` contains the fields:
- `dt`: the time step

## Problem Type

### Constructors

- `ImplicitDiscreteProblem(f::ImplicitDiscreteFunction, u0, tspan, p = NullParameters(); kwargs...)` :
  Defines the discrete problem with the specified functions.
- `ImplicitDiscreteProblem{isinplace, specialize}(f, u0, tspan, p = NullParameters(); kwargs...)` :
  Defines the discrete problem with the specified functions.
- `ImplicitDiscreteProblem{isinplace, specialize}(u0, tspan, p = NullParameters(); kwargs...)` :
  Defines the discrete problem with the identity map.

`isinplace` optionally sets whether the function is inplace or not. This is
determined automatically, but not inferred. `specialize` optionally controls
the specialization level. See
[Specialization Levels](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#specialization_levels)
for more details. The default is `AutoSpecialize`.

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

* `f`: The function in the map.
* `u0`: The initial condition.
* `tspan`: The timespan for the problem.
* `p`: The parameters for the problem. Defaults to `NullParameters`
* `kwargs`: The keyword arguments passed onto the solves.

#### Note About Timing

Note that if no `dt` and not `tstops` is given, it's assumed that `dt=1` and thus
`tspan=(0,n)` will solve for `n` iterations. If in the solver `dt` is given, then
the number of iterations will change. And if `tstops` is not empty, the solver will
revert to the standard behavior of fixed timestep methods, which is "step to each
tstop".
"""
struct ImplicitDiscreteProblem{uType, tType, isinplace, P, F, K} <:
    AbstractDiscreteProblem{uType, tType, isinplace}
    """The function in the map."""
    f::F
    """The initial condition."""
    u0::uType
    """The timespan for the problem."""
    tspan::tType
    """The parameter values of the function."""
    p::P
    """A callback to be applied to every solver which uses the problem."""
    kwargs::K
    @add_kwonly function ImplicitDiscreteProblem{iip}(
            f::ImplicitDiscreteFunction{
                iip,
            },
            u0, tspan::Tuple,
            p = NullParameters();
            kwargs...
        ) where {iip}
        _u0 = prepare_initial_state(u0)
        _tspan = promote_tspan(tspan)
        warn_paramtype(p)
        new{
            typeof(_u0), typeof(_tspan), isinplace(f, 5),
            typeof(p),
            typeof(f), typeof(kwargs),
        }(
            f,
            _u0,
            _tspan,
            p,
            kwargs
        )
    end

    function ImplicitDiscreteProblem{iip}(
            f, u0, tspan, p = NullParameters();
            kwargs...
        ) where {iip}
        return ImplicitDiscreteProblem(ImplicitDiscreteFunction{iip}(f), u0, tspan, p; kwargs...)
    end
end

"""
    ImplicitDiscreteProblem{isinplace}(f, u0, tspan, p = NullParameters(), callback = nothing)

Defines a discrete problem with the specified functions.
"""
function ImplicitDiscreteProblem(
        f::ImplicitDiscreteFunction, u0, tspan::Tuple,
        p = NullParameters(); kwargs...
    )
    return ImplicitDiscreteProblem{isinplace(f, 5)}(f, u0, tspan, p; kwargs...)
end

function ImplicitDiscreteProblem(
        f, u0, tspan, p = NullParameters();
        kwargs...
    )
    iip = isinplace(f, 5)
    return ImplicitDiscreteProblem(ImplicitDiscreteFunction{iip}(f), u0, tspan, p; kwargs...)
end

function ConstructionBase.constructorof(::Type{P}) where {P <: ImplicitDiscreteProblem}
    return function ctor(f, u0, tspan, p, kw)
        if f isa AbstractDiscreteFunction
            iip = isinplace(f)
        else
            iip = isinplace(f, 5)
        end
        return ImplicitDiscreteProblem{iip}(f, u0, tspan, p; kw...)
    end
end

"""
    ImplicitDiscreteAliasSpecifier(;
        alias_p = nothing, alias_f = nothing, alias_u0 = nothing, alias = nothing
    )

Control which `ImplicitDiscreteProblem` inputs a solver may alias.

`alias_u0` controls the initial state, `alias_p` controls the parameter object,
and `alias_f` controls the implicit discrete function object. A value of
`nothing` delegates to the solver default. Set `alias = true` or
`alias = false` to apply the same policy to all stored fields.

### Keywords

* `alias_p::Union{Bool, Nothing}`: alias the parameter object.
* `alias_f::Union{Bool, Nothing}`: alias the implicit discrete function object.
* `alias_u0::Union{Bool, Nothing}`: alias the `u0` array.
* `alias::Union{Bool, Nothing}`: set every stored field of the `ImplicitDiscreteAliasSpecifier`.
"""
struct ImplicitDiscreteAliasSpecifier{P, F, U0} <: AbstractAliasSpecifier
    alias_p::Union{Bool, Nothing}
    alias_f::Union{Bool, Nothing}
    alias_u0::Union{Bool, Nothing}

    function ImplicitDiscreteAliasSpecifier(;
            alias_p = nothing, alias_f = nothing, alias_u0 = nothing,
            alias_du0 = nothing, alias = nothing
        )
        return if alias == true
            new{true, true, true}(true, true, true)
        elseif alias == false
            new{false, false, false}(false, false, false)
        elseif isnothing(alias)
            flags = _alias_flags(alias_p, alias_f, alias_u0)
            new{flags...}(flags...)
        end
    end
end

function Base.getproperty(::ImplicitDiscreteAliasSpecifier{P, F, U0}, s::Symbol) where {P, F, U0}
    s === :alias_p && return P
    s === :alias_f && return F
    s === :alias_u0 && return U0
    throw(ArgumentError("ImplicitDiscreteAliasSpecifier has no field $s"))
end
Base.propertynames(::ImplicitDiscreteAliasSpecifier) = (:alias_p, :alias_f, :alias_u0)
