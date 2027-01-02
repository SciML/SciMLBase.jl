"""
$(TYPEDEF)

Marker for the standard first-order ODE problem representation.

`StandardODEProblem()` is the default `problem_type` metadata stored by
`ODEProblem` and `ImmutableODEProblem` when a problem is represented directly as
`du/dt = f(u, p, t)` or
`M * du/dt = f(u, p, t)`. It distinguishes this layout from specialized ODE
encodings, such as dynamical, split, second-order, or incrementing
representations, while keeping all of them under the common
[`AbstractODEProblem`](@ref) interface.

Users normally do not need to construct this marker directly. Solver
implementations may test `problem_type(prob) isa StandardODEProblem` when they
need behavior specific to the standard ODE layout; generic ODE code should
prefer the [`AbstractODEProblem`](@ref) interface and problem traits.
"""
struct StandardODEProblem end

"""
Defines an ordinary differential equation (ODE) problem.
Documentation Page: <https://docs.sciml.ai/DiffEqDocs/stable/types/ode_types/>

## Mathematical Specification of an ODE Problem

To define an ODE Problem, you simply need to give the function ``f`` and the initial
condition ``u_0`` which define an ODE:

```math
M \\frac{du}{dt} = f(u,p,t)
```

There are two different ways of specifying `f`:
- `f(du,u,p,t)`: in-place. Memory-efficient when avoiding allocations. Best option for most
  cases unless mutation is not allowed.
- `f(u,p,t)`: returning `du`. Less memory-efficient way, particularly suitable when mutation
  is not allowed (e.g. with certain automatic differentiation packages such as Zygote).

`u₀` should be an AbstractArray (or number) whose geometry matches the desired geometry of `u`.
Note that we are not limited to numbers or vectors for `u₀`; one is allowed to
provide `u₀` as arbitrary matrices / higher dimension tensors as well.

For the mass matrix ``M``, see the documentation of `ODEFunction`.

## Problem Type

### Constructors

`ODEProblem` can be constructed by first building an `ODEFunction` or
by simply passing the ODE right-hand side to the constructor. The constructors
are:

- `ODEProblem(f::ODEFunction,u0,tspan,p=NullParameters();kwargs...)`
- `ODEProblem{isinplace,specialize}(f,u0,tspan,p=NullParameters();kwargs...)` :
  Defines the ODE with the specified functions. `isinplace` optionally sets whether
  the function is inplace or not. This is determined automatically, but not inferred.
  `specialize` optionally controls the specialization level. See the
  [Specialization Levels](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#specialization_levels)
  for more details. The default is `AutoSpecialize`.

For more details on the in-place and specialization controls, see the ODEFunction
documentation.

Parameters are optional, and if not given, then a `NullParameters()` singleton
will be used which will throw nice errors if you try to index non-existent
parameters. Any extra keyword arguments are passed on to the solvers. For example,
if you set a `callback` in the problem, then that `callback` will be added in
every solve call.

For specifying Jacobians and mass matrices, see the `ODEFunction` documentation.

### Fields

- `f`: The function in the ODE.
- `u0`: The initial condition.
- `tspan`: The timespan for the problem.
- `p`: The parameters.
- `kwargs`: The keyword arguments passed onto the solves.

## Example Problem

```julia
using SciMLBase
function lorenz!(du, u, p, t)
    du[1] = 10.0(u[2] - u[1])
    du[2] = u[1] * (28.0 - u[3]) - u[2]
    du[3] = u[1] * u[2] - (8 / 3) * u[3]
    return
end
u0 = [1.0;0.0;0.0]
tspan = (0.0, 100.0)
prob = ODEProblem(lorenz!, u0, tspan)

# Test that it worked
using OrdinaryDiffEq
sol = solve(prob, Tsit5())
using Plots; plot(sol, vars = (1, 2, 3))
```

## More Example Problems

Example problems can be found in [DiffEqProblemLibrary.jl](https://github.com/SciML/DiffEqProblemLibrary.jl).

To use a sample problem, such as `prob_ode_linear`, you can do something like:

```julia
#] add ODEProblemLibrary
using ODEProblemLibrary
prob = ODEProblemLibrary.prob_ode_linear
sol = solve(prob)
```
"""
mutable struct ODEProblem{uType, tType, isinplace, P, F, K, PT} <:
    AbstractODEProblem{uType, tType, isinplace}
    """The ODE is `du = f(u,p,t)` for out-of-place and f(du,u,p,t) for in-place."""
    f::F
    """The initial condition is `u(tspan[1]) = u0`."""
    u0::uType
    """The solution `u(t)` will be computed for `tspan[1] ≤ t ≤ tspan[2]`."""
    tspan::tType
    """Constant parameters to be supplied as the second argument of `f`."""
    p::P
    """A callback to be applied to every solver which uses the problem."""
    kwargs::K
    """An internal argument for storing traits about the solving process."""
    problem_type::PT
    @add_kwonly function ODEProblem{iip}(
            f::AbstractODEFunction{iip},
            u0, tspan, p = NullParameters(),
            problem_type = StandardODEProblem();
            kwargs...
        ) where {iip}
        _u0 = prepare_initial_state(u0)
        _tspan = promote_tspan(tspan)
        warn_paramtype(p)
        new{
            typeof(_u0), typeof(_tspan),
            isinplace(f), typeof(p), typeof(f),
            typeof(kwargs),
            typeof(problem_type),
        }(
            f,
            _u0,
            _tspan,
            p,
            kwargs,
            problem_type
        )
    end

    """
        ODEProblem{isinplace}(f, u0, tspan, p = NullParameters(), callback = CallbackSet())

    Define an ODE problem with the specified function.
    `isinplace` optionally sets whether the function is inplace or not.
    This is determined automatically, but not inferred.
    """
    function ODEProblem{iip}(f, u0, tspan, p = NullParameters(); kwargs...) where {iip}
        _u0 = prepare_initial_state(u0)
        _tspan = promote_tspan(tspan)
        _f = ODEFunction{iip, DEFAULT_SPECIALIZATION}(f)
        return ODEProblem(_f, _u0, _tspan, p; kwargs...)
    end

    @add_kwonly function ODEProblem{iip, recompile}(
            f, u0, tspan, p = NullParameters();
            kwargs...
        ) where {iip, recompile}
        ODEProblem{iip}(ODEFunction{iip, recompile}(f), u0, tspan, p; kwargs...)
    end

    function ODEProblem{iip, FunctionWrapperSpecialize}(
            f, u0, tspan, p = NullParameters();
            kwargs...
        ) where {iip}
        _u0 = prepare_initial_state(u0)
        _tspan = promote_tspan(tspan)
        raw = f
        props = (;)
        if f isa ODEFunction
            raw = unwrapped_f(f.f)
            props = getproperties(f)
            props = @delete props.f
        end
        if !(raw isa FunctionWrappersWrappers.FunctionWrappersWrapper)
            if iip
                ff = ODEFunction{iip, FunctionWrapperSpecialize}(
                    wrapfun_iip(
                        raw,
                        (
                            _u0, _u0, p,
                            _tspan[1],
                        )
                    );
                    props...
                )
            else
                ff = ODEFunction{iip, FunctionWrapperSpecialize}(
                    wrapfun_oop(
                        raw,
                        (
                            _u0, p,
                            _tspan[1],
                        )
                    );
                    props...
                )
            end
        else
            ff = ODEFunction{iip, FunctionWrapperSpecialize}(raw; props...)
        end
        return ODEProblem{iip}(ff, _u0, _tspan, p; kwargs...)
    end
end

function Base.setproperty!(prob::ODEProblem, s::Symbol, v)
    @warn "Mutation of ODEProblem detected. SciMLBase v2.0 has made ODEProblem temporarily mutable in order to allow for interfacing with EnzymeRules due to a current limitation in the rule system. This change is only intended to be temporary and ODEProblem will return to being a struct in a later non-breaking release. Do not rely on this behavior, use with caution."
    return Base.setfield!(prob, s, v)
end

function Base.setproperty!(prob::ODEProblem, s::Symbol, v, order::Symbol)
    @warn "Mutation of ODEProblem detected. SciMLBase v2.0 has made ODEProblem temporarily mutable in order to allow for interfacing with EnzymeRules due to a current limitation in the rule system. This change is only intended to be temporary and ODEProblem will return to being a struct in a later non-breaking release. Do not rely on this behavior, use with caution."
    return Base.setfield!(prob, s, v, order)
end

function ConstructionBase.constructorof(::Type{P}) where {P <: ODEProblem}
    return function ctor(f, u0, tspan, p, kw, pt)
        if f isa AbstractODEFunction
            iip = isinplace(f)
        else
            iip = isinplace(f, 4)
        end
        return ODEProblem{iip}(f, u0, tspan, p, pt; kw...)
    end
end

"""
    ODEProblem(f::ODEFunction, u0, tspan, p = NullParameters(), callback = CallbackSet())

Define an ODE problem from an [`ODEFunction`](@ref).
"""
function ODEProblem(f::AbstractODEFunction, u0, tspan, args...; kwargs...)
    return ODEProblem{isinplace(f)}(f, u0, tspan, args...; kwargs...)
end

# In-place `SplitFunction` evaluation needs a temporary buffer (`_func_cache`).
# `SplitODEProblem` always allocates it from `u0`; bare `ODEProblem(sf, u0, tspan)`
# must do the same so `f(du,u,p,t)` does not call `get_tmp(nothing, du)`.
# The buffer must be a copy: `DiffCache(u0)` keeps the passed array itself as the
# primary buffer, so `f(du,u,p,t)` would evaluate `f1` into `u0`'s memory.
function ODEProblem(f::SplitFunction, u0, tspan, args...; kwargs...)
    iip = isinplace(f)
    if iip && f._func_cache === nothing
        _func_cache = typeof(u0) <: AbstractArray{<:Number} ? DiffCache(copy(u0)) :
            copy(u0)
        f = remake(f; _func_cache)
    end
    return ODEProblem{iip}(f, u0, tspan, args...; kwargs...)
end

@inline function _is_rcall_func(f)
    F = typeof(f)
    return (hasfield(F, :r) && fieldtype(F, :r) isa DataType && fieldtype(F, :r).name.name === :RObject) ||
        (F isa DataType && F.name.name === :RFunction)
end

@inline function _infer_ode_isinplace(f, u0, p, tspan)
    if !(f isa AbstractSciMLFunction) &&
            !(f isa ComposedFunction) &&
            !_is_rcall_func(f) &&
            !(f isa RuntimeGeneratedFunctions.RuntimeGeneratedFunction) &&
            !(f isa FunctionWrappersWrappers.FunctionWrappersWrapper) &&
            tspan isa Tuple && !isempty(tspan)
        t0 = first(tspan)
        if applicable(f, u0, u0, p, t0)
            return true
        elseif applicable(f, u0, p, t0)
            return false
        end
    end
    return isinplace(f, 4)
end

function ODEProblem(f, u0, tspan, p = NullParameters(); kwargs...)
    _u0 = prepare_initial_state(u0)
    _tspan = promote_tspan(tspan)
    iip = _infer_ode_isinplace(f, _u0, p, _tspan)
    return if iip
        _f = ODEFunction{true, DEFAULT_SPECIALIZATION}(f)
        ODEProblem(_f, _u0, _tspan, p; kwargs...)
    else
        _f = ODEFunction{false, DEFAULT_SPECIALIZATION}(f)
        ODEProblem(_f, _u0, _tspan, p; kwargs...)
    end
end

"""
$(TYPEDEF)

Marker supertype for structured ODE problem layouts.

Subtypes identify ODE problems that are constructed from partitioned or
second-order dynamics and then stored in the common `ODEProblem` representation.
The concrete marker is available through
[`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits)
so solvers can preserve structure when they support specialized methods.
"""
abstract type AbstractDynamicalODEProblem end

"""

Defines a dynamical ordinary differential equation (ODE) problem.
Documentation Page: <https://docs.sciml.ai/DiffEqDocs/stable/types/dynamical_types/>

Dynamical ordinary differential equations, such as those arising from the definition
of a Hamiltonian system or a second order ODE, have a special structure that can be
utilized in the solution of the differential equation. On this page, we describe
how to define second order differential equations for their efficient numerical solution.

## Mathematical Specification of a Dynamical ODE Problem

These algorithms require a Partitioned ODE of the form:

```math
\\begin{align*}
\\frac{dv}{dt} &= f_1(u,t) \\\\
\\frac{du}{dt} &= f_2(v) \\\\
\\end{align*}
```
This is a Partitioned ODE partitioned into two groups, so the functions should be
specified as `f1(dv,v,u,p,t)` and `f2(du,v,u,p,t)` (in the inplace form), where `f1`
is independent of `v` (unless specified by the solver), and `f2` is independent
of `u` and `t`. This includes discretizations arising from
`SecondOrderODEProblem`s where the velocity is not used in the acceleration function,
and Hamiltonians where the potential is (or can be) time-dependent, but the kinetic
energy is only dependent on `v`.

Note that some methods assume that the integral of `f2` is a quadratic form. That
means that `f2 = v'*M*v`, i.e. ``∫ f_2 = \\frac{1}{2} m v^2``, giving `du = v`.
This is equivalent to saying that the kinetic energy is related to ``v^2``. The
methods which require this assumption will lose accuracy if this assumption is
violated. Methods listed make note of this requirement with "Requires
quadratic kinetic energy".

### Constructor

```julia
DynamicalODEProblem(f::DynamicalODEFunction, v0, u0, tspan, p = NullParameters(); kwargs...)
DynamicalODEProblem{isinplace}(f1, f2, v0, u0, tspan, p = NullParameters(); kwargs...)
```

Defines the ODE with the specified functions. `isinplace` optionally sets whether
the function is inplace or not. This is determined automatically, but not inferred.

Parameters are optional, and if not given, then a `NullParameters()` singleton
will be used which will throw nice errors if you try to index non-existent
parameters. Any extra keyword arguments are passed on to the solvers. For example,
if you set a `callback` in the problem, then that `callback` will be added in
every solve call.

### Fields

* `f1` and `f2`: The functions in the ODE.
* `v0` and `u0`: The initial conditions.
* `tspan`: The timespan for the problem.
* `p`: The parameters for the problem. Defaults to `NullParameters`
* `kwargs`: The keyword arguments passed onto the solves.
"""
struct DynamicalODEProblem{iip} <: AbstractDynamicalODEProblem end

"""
    DynamicalODEProblem(f::DynamicalODEFunction, v0, u0, tspan, p = NullParameters(), callback = CallbackSet())

Define a dynamical ODE function from a [`DynamicalODEFunction`](@ref).
"""
function DynamicalODEProblem(
        f::DynamicalODEFunction, v0, u0, tspan, p = NullParameters();
        kwargs...
    )
    iip = isinplace(f)
    _u0 = ArrayPartition(v0, u0)
    _tspan = tspan
    if specialization(f) === FunctionWrapperSpecialize
        _u0 = prepare_initial_state(_u0)
        _tspan = promote_tspan(tspan)
        f = _functionwrapper_specialize_dynamical(f, _u0, p, _tspan[1])
    end
    return ODEProblem(
        f, _u0, _tspan, p, DynamicalODEProblem{iip}(); kwargs...
    )
end
function DynamicalODEProblem(f1, f2, v0, u0, tspan, p = NullParameters(); kwargs...)
    return DynamicalODEProblem(
        DynamicalODEFunction(f1, f2), v0, u0, tspan, p; kwargs...
    )
end

function DynamicalODEProblem{iip}(
        f1, f2, v0, u0, tspan, p = NullParameters();
        kwargs...
    ) where {iip}
    return ODEProblem(
        DynamicalODEFunction{iip}(f1, f2), ArrayPartition(v0, u0), tspan, p,
        DynamicalODEProblem{iip}(); kwargs...
    )
end

"""

Defines a second order ordinary differential equation (ODE) problem.
Documentation Page: <https://docs.sciml.ai/DiffEqDocs/stable/types/dynamical_types/>

## Mathematical Specification of a 2nd Order ODE Problem

To define a 2nd Order ODE Problem, you simply need to give the function ``f``
and the initial condition ``u_0`` which define an ODE:

```math
u'' = f(u',u,p,t)
```

`f` should be specified as `f(du,u,p,t)` (or in-place as `f(ddu,du,u,p,t)`), and `u₀`
should be an AbstractArray (or number) whose geometry matches the desired
geometry of `u`. Note that we are not limited to numbers or vectors for `u₀`;
one is allowed to provide `u₀` as arbitrary matrices / higher dimension tensors
as well.

From this form, a dynamical ODE:

```math
\\begin{align*}
v' &= f(v,u,p,t) \\\\
u' &= v
\\end{align*}
```

is generated.

### Constructors

```julia
SecondOrderODEProblem{isinplace}(f, du0, u0, tspan, callback = CallbackSet())
```

Defines the ODE with the specified functions.

### Fields

* `f`: The function for the second derivative.
* `du0`: The initial derivative.
* `u0`: The initial condition.
* `tspan`: The timespan for the problem.
* `callback`: A callback to be applied to every solver which uses the problem.
  Defaults to nothing.
"""
struct SecondOrderODEProblem{iip} <: AbstractDynamicalODEProblem end
function SecondOrderODEProblem(f, du0, u0, tspan, p = NullParameters(); kwargs...)
    iip = isinplace(f, 5)
    return SecondOrderODEProblem{iip}(f, du0, u0, tspan, p; kwargs...)
end

function SecondOrderODEProblem{iip}(
        f, du0, u0, tspan, p = NullParameters();
        kwargs...
    ) where {iip}
    if iip
        f2 = function (du, v, u, p, t)
            return du .= v
        end
    else
        f2 = function (v, u, p, t)
            return v
        end
    end
    _u0 = ArrayPartition((du0, u0))
    return ODEProblem(
        DynamicalODEFunction{iip}(f, f2), _u0, tspan, p,
        SecondOrderODEProblem{iip}(); kwargs...
    )
end
function SecondOrderODEProblem(
        f::DynamicalODEFunction, du0, u0, tspan,
        p = NullParameters(); kwargs...
    )
    iip = isinplace(f)
    _u0 = ArrayPartition((du0, u0))
    if _is_absent_dynamical_component(f.f2)
        if iip
            f2 = function (du, v, u, p, t)
                return du .= v
            end
        else
            f2 = function (v, u, p, t)
                return v
            end
        end
        f = if specialization(f) === FunctionWrapperSpecialize
            _rebuild_dynamical_function(f, f.f1, f2, FunctionWrapperSpecialize)
        else
            remake(f; f2)
        end
    elseif specialization(f) !== FunctionWrapperSpecialize
        f = remake(f)
    end
    _tspan = tspan
    if specialization(f) === FunctionWrapperSpecialize
        _u0 = prepare_initial_state(_u0)
        _tspan = promote_tspan(tspan)
        f = _functionwrapper_specialize_dynamical(f, _u0, p, _tspan[1])
    end
    return ODEProblem(
        f, _u0, _tspan, p, SecondOrderODEProblem{iip}(); kwargs...
    )
end

"""
$(TYPEDEF)

Marker supertype for split ODE problem layouts.

Subtypes identify ODEs whose right-hand side is supplied as a split function,
usually to expose additive, linear, stiff, or nonstiff structure to solvers.
Split constructors expose this marker through [`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits) while using
the ordinary `ODEProblem` storage layout.
"""
abstract type AbstractSplitODEProblem end

"""

Defines a split ordinary differential equation (ODE) problem.
Documentation Page: <https://docs.sciml.ai/DiffEqDocs/stable/types/split_ode_types/>

## Mathematical Specification of a Split ODE Problem

To define a `SplitODEProblem`, you simply need to give two functions
``f_1`` and ``f_2`` along with an initial condition ``u_0`` which
define an ODE:

```math
\\frac{du}{dt} =  f_1(u,p,t) + f_2(u,p,t)
```

`f` should be specified as `f(u,p,t)` (or in-place as `f(du,u,p,t)`), and `u₀` should
be an AbstractArray (or number) whose geometry matches the desired geometry of `u`.
Note that we are not limited to numbers or vectors for `u₀`; one is allowed to
provide `u₀` as arbitrary matrices / higher dimension tensors as well.

Many splits are at least partially linear. That is the equation:

```math
\\frac{du}{dt} =  Au + f_2(u,p,t)
```

For how to define a linear function `A`, see the documentation for the
[AbstractSciMLOperator](https://docs.sciml.ai/SciMLOperators/stable/interface/).

### Constructors

```julia
SplitODEProblem(f::SplitFunction, u0, tspan, p = NullParameters(); kwargs...)
SplitODEProblem{isinplace}(f1, f2, u0, tspan, p = NullParameters(); kwargs...)
```

The `isinplace` parameter can be omitted and will be determined using the signature of `f2`.
Note that both `f1` and `f2` should support the in-place style if `isinplace` is `true` or they
should both support the out-of-place style if `isinplace` is `false`. You cannot mix up the two styles.

Parameters are optional, and if not given, then a `NullParameters()` singleton
will be used which will throw nice errors if you try to index non-existent
parameters. Any extra keyword arguments are passed on to the solvers. For example,
if you set a `callback` in the problem, then that `callback` will be added in
every solve call.

Under the hood, a `SplitODEProblem` is just a regular `ODEProblem` whose `f` is a `SplitFunction`.
Therefore, you can solve a `SplitODEProblem` using the same solvers for `ODEProblem`.
Solver packages document which methods specialize on split structure.

For specifying Jacobians and mass matrices, see the
[SciMLFunctions interface](https://docs.sciml.ai/SciMLBase/stable/interfaces/SciMLFunctions/)
page.

### Fields

* `f1`, `f2`: The functions in the ODE.
* `u0`: The initial condition.
* `tspan`: The timespan for the problem.
* `p`: The parameters for the problem. Defaults to `NullParameters`
* `kwargs`: The keyword arguments passed onto the solves.
"""
struct SplitODEProblem{iip} <: AbstractSplitODEProblem end

function SplitODEProblem(f1, f2, u0, tspan, p = NullParameters(); kwargs...)
    f = SplitFunction(f1, f2)
    return SplitODEProblem(f, u0, tspan, p; kwargs...)
end

function SplitODEProblem{iip}(
        f1, f2, u0, tspan, p = NullParameters();
        kwargs...
    ) where {iip}
    f = SplitFunction{iip}(f1, f2)
    return SplitODEProblem(f, u0, tspan, p; kwargs...)
end

"""
$(SIGNATURES)

Define a split ODE problem from a [`SplitFunction`](@ref).
"""
function SplitODEProblem(f::SplitFunction, u0, tspan, p = NullParameters(); kwargs...)
    return SplitODEProblem{isinplace(f)}(f, u0, tspan, p; kwargs...)
end
function SplitODEProblem{iip}(
        f::SplitFunction, u0, tspan, p = NullParameters();
        kwargs...
    ) where {iip}
    if f._func_cache === nothing && iip
        # A copy, not `u0` itself: `DiffCache(u0)` would keep `u0` as the primary
        # buffer and a direct `f(du,u,p,t)` would evaluate `f1` into `u0`'s memory.
        _func_cache = typeof(u0) <: AbstractArray{<:Number} ? DiffCache(copy(u0)) :
            copy(u0)
        f = remake(f; _func_cache)
    end
    return ODEProblem(f, u0, tspan, p, SplitODEProblem{iip}(); kwargs...)
end

"""
$(TYPEDEF)

Internal supertype for incrementing ODE constructor tags. Concrete tags record
the in-place convention while [`IncrementingODEProblem`](@ref) converts the
input into an `ODEProblem` with an [`IncrementingODEFunction`](@ref).

These tags are available from
[`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits)
on the resulting problem;
they are not standalone problem containers. Solvers that require incrementing
evaluation may dispatch on the tag or the wrapped function, but ordinary ODE
tooling should use the returned `ODEProblem` interface.
"""
abstract type AbstractIncrementingODEProblem end

"""
    IncrementingODEProblem(f, u0, tspan, p = NullParameters(); kwargs...)
    IncrementingODEProblem{iip}(f, u0, tspan, p = NullParameters(); kwargs...)

Construct an experimental ODE problem for a model function that can update an
existing derivative buffer in an incrementing form.

The constructor wraps `f` in an [`IncrementingODEFunction`](@ref), exposes an
`IncrementingODEProblem{iip}` tag through
[`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits),
and returns a standard `ODEProblem`. The result therefore follows the ordinary ODE problem
field, symbolic-indexing, keyword-forwarding, and solve interfaces.

Low-storage solvers commonly use the in-place convention
`f(du, u, p, t, alpha, beta)`, with the contract
`du = alpha * F(u, p, t) + beta * du`. SciMLBase forwards these calls but does
not synthesize the scaling operation; the wrapped model function must implement
the call forms required by the selected solver.

Use the explicit `IncrementingODEProblem{iip}` form when optional arguments or
multiple methods make the mutation convention ambiguous to arity-based
inference.
"""
struct IncrementingODEProblem{iip} <: AbstractIncrementingODEProblem end

function IncrementingODEProblem(f, u0, tspan, p = NullParameters(); kwargs...)
    f = IncrementingODEFunction(f)
    return IncrementingODEProblem(f, u0, tspan, p; kwargs...)
end

function IncrementingODEProblem{iip}(
        f, u0, tspan, p = NullParameters();
        kwargs...
    ) where {iip}
    f = IncrementingODEFunction{iip}(f)
    return IncrementingODEProblem(f, u0, tspan, p; kwargs...)
end

function IncrementingODEProblem(
        f::IncrementingODEFunction, u0, tspan, p = NullParameters();
        kwargs...
    )
    return IncrementingODEProblem{isinplace(f)}(f, u0, tspan, p; kwargs...)
end

function IncrementingODEProblem{iip}(
        f::IncrementingODEFunction, u0, tspan,
        p = NullParameters(); kwargs...
    ) where {iip}
    return ODEProblem(f, u0, tspan, p, IncrementingODEProblem{iip}(); kwargs...)
end

"""
    ODEAliasSpecifier(;
        alias_p = nothing, alias_f = nothing, alias_u0 = nothing,
        alias_du0 = nothing, alias_tstops = nothing, alias = nothing
    )

Control which ODE problem inputs and solver option arrays may be aliased.

`alias_u0` controls the initial state, `alias_du0` controls an initial
derivative array when the problem representation has one, `alias_p` controls the
parameter object, `alias_f` controls the function object, and `alias_tstops`
controls the `tstops` vector passed to the solver. A value of `nothing`
delegates to the solver default. Set `alias = true` or `alias = false` to apply
the same policy to all fields.

### Keywords

* `alias_p::Union{Bool, Nothing}`: alias the parameter object.
* `alias_f::Union{Bool, Nothing}`: alias the ODE function object.
* `alias_u0::Union{Bool, Nothing}`: alias the `u0` array.
* `alias_du0::Union{Bool, Nothing}`: alias the `du0` array, when present.
* `alias_tstops::Union{Bool, Nothing}`: alias the `tstops` array.
* `alias::Union{Bool, Nothing}`: set every field of the `ODEAliasSpecifier`.
"""
struct ODEAliasSpecifier <: AbstractAliasSpecifier
    alias_p::Union{Bool, Nothing}
    alias_f::Union{Bool, Nothing}
    alias_u0::Union{Bool, Nothing}
    alias_du0::Union{Bool, Nothing}
    alias_tstops::Union{Bool, Nothing}

    function ODEAliasSpecifier(;
            alias_p = nothing, alias_f = nothing, alias_u0 = nothing,
            alias_du0 = nothing, alias_tstops = nothing, alias = nothing
        )
        return if alias == true
            new(true, true, true, true, true)
        elseif alias == false
            new(false, false, false, false, false)
        elseif isnothing(alias)
            new(alias_p, alias_f, alias_u0, alias_du0, alias_tstops)
        end
    end
end

struct ImmutableODEProblem{uType, tType, isinplace, P, F, K, PT} <:
    AbstractODEProblem{uType, tType, isinplace}
    """The ODE is `du = f(u,p,t)` for out-of-place and f(du,u,p,t) for in-place."""
    f::F
    """The initial condition is `u(tspan[1]) = u0`."""
    u0::uType
    """The solution `u(t)` will be computed for `tspan[1] ≤ t ≤ tspan[2]`."""
    tspan::tType
    """Constant parameters to be supplied as the second argument of `f`."""
    p::P
    """A callback to be applied to every solver which uses the problem."""
    kwargs::K
    """An internal argument for storing traits about the solving process."""
    problem_type::PT
    @add_kwonly function ImmutableODEProblem{iip}(
            f::AbstractODEFunction{iip},
            u0, tspan, p = NullParameters(),
            problem_type = StandardODEProblem();
            kwargs...
        ) where {iip}
        _u0 = prepare_initial_state(u0)
        _tspan = promote_tspan(tspan)
        warn_paramtype(p)
        new{
            typeof(_u0), typeof(_tspan),
            isinplace(f), typeof(p), typeof(f),
            typeof(kwargs),
            typeof(problem_type),
        }(
            f,
            _u0,
            _tspan,
            p,
            kwargs,
            problem_type
        )
    end

    """
        ImmutableODEProblem{isinplace}(f, u0, tspan, p = NullParameters(), callback = CallbackSet())

    Define an ODE problem with the specified function.
    `isinplace` optionally sets whether the function is inplace or not.
    This is determined automatically, but not inferred.
    """
    function ImmutableODEProblem{iip}(
            f,
            u0,
            tspan,
            p = NullParameters();
            kwargs...
        ) where {iip}
        _u0 = prepare_initial_state(u0)
        _tspan = promote_tspan(tspan)
        _f = ODEFunction{iip, DEFAULT_SPECIALIZATION}(f)
        return ImmutableODEProblem(_f, _u0, _tspan, p; kwargs...)
    end

    @add_kwonly function ImmutableODEProblem{iip, recompile}(
            f, u0, tspan,
            p = NullParameters();
            kwargs...
        ) where {iip, recompile}
        ImmutableODEProblem{iip}(ODEFunction{iip, recompile}(f), u0, tspan, p; kwargs...)
    end
end

"""
    ImmutableODEProblem(f::ODEFunction, u0, tspan, p = NullParameters(), callback = CallbackSet())

Define an ODE problem from an [`ODEFunction`](@ref).
"""
function ImmutableODEProblem(f::AbstractODEFunction, u0, tspan, args...; kwargs...)
    return ImmutableODEProblem{isinplace(f)}(f, u0, tspan, args...; kwargs...)
end

function ImmutableODEProblem(f, u0, tspan, p = NullParameters(); kwargs...)
    iip = isinplace(f, 4)
    _u0 = prepare_initial_state(u0)
    _tspan = promote_tspan(tspan)
    _f = ODEFunction{iip, DEFAULT_SPECIALIZATION}(f)
    return ImmutableODEProblem(_f, _u0, _tspan, p; kwargs...)
end

staticarray_itize(x) = x
staticarray_itize(x::Vector) = StaticArraysCore.SVector{length(x)}(x)
staticarray_itize(x::StaticArraysCore.SizedVector) = StaticArraysCore.SVector{length(x)}(x)
staticarray_itize(x::Matrix) = StaticArraysCore.SMatrix{size(x)...}(x)
staticarray_itize(x::StaticArraysCore.SizedMatrix) = StaticArraysCore.SMatrix{size(x)...}(x)

function Base.convert(::Type{ImmutableODEProblem}, prob::T) where {T <: ODEProblem}
    return ImmutableODEProblem(
        prob.f,
        staticarray_itize(prob.u0),
        prob.tspan,
        staticarray_itize(prob.p),
        prob.problem_type;
        prob.kwargs...
    )
end
