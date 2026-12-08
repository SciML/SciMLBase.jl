"""
$(TYPEDEF)

Marker for multi-point first-order BVP layouts.

`StandardBVProblem()` identifies boundary value problems whose boundary
condition is supplied as one residual function over the current solution values
and mesh. It is returned by [`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits) for a `BVProblem` that does
not use separate endpoint boundary-condition functions.
"""
struct StandardBVProblem end

"""
$(TYPEDEF)

Marker for two-point first-order BVP layouts.

`TwoPointBVProblem{iip}` identifies BVPs whose boundary condition is supplied as
a pair of endpoint residual functions. The `iip` parameter records the in-place
convention of the associated `BVPFunction` used for type-stable construction.
"""
struct TwoPointBVProblem{iip} end # The iip is needed to make type stable construction easier

"""

Defines an BVP problem.
Documentation Page: <https://docs.sciml.ai/DiffEqDocs/stable/types/bvp_types/>

## Mathematical Specification of a BVP Problem

To define a BVP Problem, you simply need to give the function ``f`` and the initial
condition ``u_0`` which define an ODE:

```math
\\frac{du}{dt} = f(u,p,t)
```

along with an implicit function `bc` which defines the residual equation, where

```math
bc(u,p,t) = 0
```

is the manifold on which the solution must live. A common form for this is the
two-point `BVProblem` where the manifold defines the solution at two points:

```math
\\begin{align*}
u(t_0) &= a, \\\\
u(t_f) &= b
\\end{align*}
```

## Problem Type

### Constructors

```julia
TwoPointBVProblem{isinplace}(f, bc, u0, tspan, p = NullParameters(); kwargs...)
BVProblem{isinplace}(f, bc, u0, tspan, p = NullParameters(); kwargs...)
```

or if we have an initial guess function `initialGuess(p, t)` for the given BVP,
we can pass the initial guess to the problem constructors:

```julia
TwoPointBVProblem{isinplace}(f, bc, initialGuess, tspan, p = NullParameters(); kwargs...)
BVProblem{isinplace}(f, bc, initialGuess, tspan, p = NullParameters(); kwargs...)
```

For any BVP problem type, `bc` must be inplace if `f` is inplace. Otherwise it must be
out-of-place.

If the bvp is a StandardBVProblem (also known as a Multi-Point BV Problem) it must define
either of the following functions

```julia
bc!(residual, u, p, t)
residual = bc(u, p, t)
```

where `residual` computed from the current `u`. `u` is an array of solution values
where `u[i]` is at time `t[i]`, while `p` are the parameters. For a `TwoPointBVProblem`,
`t = tspan`. For the more general `BVProblem`, `u` can be all of the internal
time points, and for shooting type methods `u=sol` the ODE solution.
Note that all features of the `ODESolution` are present in this form.
In both cases, the size of the residual matches the size of the initial condition.

If the bvp is a TwoPointBVProblem then `bc` must be a Tuple `(bca, bcb)` and each of them
must define either of the following sets of functions:

```julia
bca!(resid_a, u_a, p)
bcb!(resid_b, u_b, p)
```

or

```julia
resid_a = bca(u_a, p)
resid_b = bcb(u_b, p)
```

where `resid_a` and `resid_b` are the residuals at the two endpoints, `u_a` and `u_b` are
the solution values at the two endpoints, and `p` are the parameters.

Parameters are optional, and if not given, then a `NullParameters()` singleton
will be used which will throw nice errors if you try to index non-existent
parameters. Any extra keyword arguments are passed on to the solvers. For example,
if you set a `callback` in the problem, then that `callback` will be added in
every solve call.

### Fields

* `f`: The function for the ODE.
* `bc`: The boundary condition function.
* `u0`: The initial condition. Either the initial condition for the ODE as an
  initial value problem, or a `Vector` of values for ``u(t_i)`` for collocation
  methods.
* `tspan`: The timespan for the problem.
* `p`: The parameters for the problem. Defaults to `NullParameters`.
* `lb`: The lower bounds for the solution variables. Defaults to `nothing`.
* `ub`: The upper bounds for the solution variables. Defaults to `nothing`.
* `lcons`: The lower bounds for the constraint residuals. Defaults to `nothing`.
* `ucons`: The upper bounds for the constraint residuals. Defaults to `nothing`.
* Construction layout: Query [`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits) to obtain either
  `StandardBVProblem` or `TwoPointBVProblem`.
* `singular_term`: The singular term of the problem. Defaults to `nothing`.
* `kwargs`: The keyword arguments passed onto the solves.

### Special Keyword Arguments

- `nlls`: Specify that the BVP is a nonlinear least squares problem. Use `Val(true)` or
  `Val(false)` for type stability. By default this is automatically inferred based on the
  size of the input and outputs, however this is type unstable for any array type that
  doesn't store array size as part of type information. If we can't reliably infer this,
  we set it to `Nothing`. Downstreams solvers must be setup to deal with this case.
"""
struct BVProblem{uType, tType, isinplace, nlls, P, F, LB, UB, LC, UC, PT, S, K} <:
    AbstractBVProblem{uType, tType, isinplace, nlls}
    f::F
    u0::uType
    tspan::tType
    p::P
    lb::LB
    ub::UB
    lcons::LC
    ucons::UC
    problem_type::PT
    singular_term::S
    kwargs::K

    @add_kwonly function BVProblem{iip}(
            f::AbstractBVPFunction{iip, TP}, u0, tspan,
            p = NullParameters(); lb = nothing, ub = nothing, lcons = nothing,
            ucons = nothing, problem_type = nothing, singular_term = nothing, nlls = nothing,
            kwargs...
        ) where {iip, TP}
        _u0 = prepare_initial_state(u0)
        _tspan = promote_tspan(tspan)
        warn_paramtype(p)
        prob_type = TP ? TwoPointBVProblem{iip}() : StandardBVProblem()
        @assert singular_term === nothing || isa(singular_term, AbstractMatrix) "Singular term must be a singular matrix or nothing."

        # Needed to ensure that `problem_type` doesn't get passed in kwargs
        if problem_type === nothing
            problem_type = prob_type
        else
            @assert prob_type === problem_type "This indicates incorrect problem type specification! Users should never pass in `problem_type` kwarg, this exists exclusively for internal use."
        end

        if nlls === nothing
            if !hasmethod(length, Tuple{typeof(_u0)})
                # If _u0 is a function for initial guess we won't be able to infer
                __u0 = _u0 isa Function ?
                    (
                        hasmethod(_u0, Tuple{typeof(p), typeof(first(_tspan))}) ?
                        _u0(p, first(_tspan)) : _u0(first(_tspan))
                    ) : nothing
            else
                __u0 = _u0
            end
            # Try to infer it
            if __u0 isa Nothing
                _nlls = Nothing
            elseif problem_type isa TwoPointBVProblem
                if f.bcresid_prototype !== nothing
                    l1, l2 = length(f.bcresid_prototype[1]), length(f.bcresid_prototype[2])
                    _nlls = l1 + l2 != length(__u0)
                else
                    # iip without bcresid_prototype is not possible
                    if !iip
                        l1 = length(f.bc[1](u0, p))
                        l2 = length(f.bc[2](u0, p))
                        _nlls = l1 + l2 != length(__u0)
                    end
                end
            else
                if f.bcresid_prototype !== nothing
                    _nlls = length(f.bcresid_prototype) != length(__u0)
                else
                    # For StandardBVProblem without bcresid_prototype, the solver
                    # creates a residual matching u0 size, so it is not NLLS.
                    _nlls = false
                end
            end
        else
            _nlls = _unwrap_val(nlls)
        end

        return new{
            typeof(_u0), typeof(_tspan), iip, _nlls, typeof(p),
            typeof(f), typeof(lb), typeof(ub), typeof(lcons), typeof(ucons),
            typeof(problem_type), typeof(singular_term), typeof(kwargs),
        }(
            f, _u0, _tspan, p, lb, ub, lcons, ucons, problem_type, singular_term, kwargs
        )
    end

    function BVProblem{iip}(f, bc, u0, tspan, p = NullParameters(); kwargs...) where {iip}
        return BVProblem(BVPFunction{iip}(f, bc), u0, tspan, p; kwargs...)
    end
end

function BVProblem(f, bc, u0, tspan, p = NullParameters(); kwargs...)
    iip = isinplace(f, 4)
    return BVProblem{iip}(BVPFunction{iip}(f, bc), u0, tspan, p; kwargs...)
end

function BVProblem(f::AbstractBVPFunction, u0, tspan, p = NullParameters(); kwargs...)
    return BVProblem{isinplace(f)}(f, u0, tspan, p; kwargs...)
end

# This is mostly a fake struct and isn't used anywhere
# But we need it for function calls like TwoPointBVProblem{iip}(...) = ...
"""
    TwoPointBVPFunction(f, bc; kwargs...)
    TwoPointBVPFunction{iip}(f, bc; kwargs...)

Construct a [`BVPFunction`](@ref) for boundary conditions evaluated separately
at the two endpoints. `bc` must contain exactly two callbacks with the same
in-place convention. Out-of-place callbacks have signatures `bca(ua, p)` and
`bcb(ub, p)`; in-place callbacks have signatures `bca!(resa, ua, p)` and
`bcb!(resb, ub, p)` and require `bcresid_prototype = (resa, resb)`.

All other keywords follow [`BVPFunction`](@ref). The returned wrapper has its
two-point layout encoded in the type so boundary-value solvers can dispatch on
it without inspecting the callbacks.
"""
struct TwoPointBVPFunction{iip} end

@inline function TwoPointBVPFunction(args...; kwargs...)
    return BVPFunction(args...; kwargs..., twopoint = Val(true))
end
@inline function TwoPointBVPFunction{iip}(args...; kwargs...) where {iip}
    return BVPFunction{iip}(args...; kwargs..., twopoint = Val(true))
end

function TwoPointBVProblem{iip}(
        f, bc, u0, tspan, p = NullParameters();
        bcresid_prototype = nothing, kwargs...
    ) where {iip}
    return TwoPointBVProblem(
        TwoPointBVPFunction{iip}(f, bc; bcresid_prototype), u0, tspan,
        p; kwargs...
    )
end
function TwoPointBVProblem(
        f, bc, u0, tspan, p = NullParameters();
        bcresid_prototype = nothing, kwargs...
    )
    return TwoPointBVProblem(
        TwoPointBVPFunction(f, bc; bcresid_prototype), u0, tspan, p;
        kwargs...
    )
end
function TwoPointBVProblem{iip}(
        f::AbstractBVPFunction{iip, twopoint}, u0, tspan,
        p = NullParameters(); kwargs...
    ) where {iip, twopoint}
    @assert twopoint "`TwoPointBVProblem` can only be used with a `TwoPointBVPFunction`. Instead of using `BVPFunction`, use `TwoPointBVPFunction` or pass a kwarg `twopoint=Val(true)` during the construction of the `BVPFunction`."
    return BVProblem{iip}(f, u0, tspan, p; kwargs...)
end
function TwoPointBVProblem(
        f::AbstractBVPFunction{iip, twopoint}, u0, tspan,
        p = NullParameters(); kwargs...
    ) where {iip, twopoint}
    @assert twopoint "`TwoPointBVProblem` can only be used with a `TwoPointBVPFunction`. Instead of using `BVPFunction`, use `TwoPointBVPFunction` or pass a kwarg `twopoint=Val(true)` during the construction of the `BVPFunction`."
    return BVProblem{iip}(f, u0, tspan, p; kwargs...)
end

# Allow previous timeseries solution
function TwoPointBVProblem(
        f::AbstractODEFunction, bc, sol::T, tspan::Tuple,
        p = NullParameters(); kwargs...
    ) where {T <: AbstractTimeseriesSolution}
    return TwoPointBVProblem(f, bc, sol.u, tspan, p; kwargs...)
end
# Allow initial guess function for the initial guess
function TwoPointBVProblem(
        f::AbstractODEFunction, bc, initialGuess, tspan::AbstractVector,
        p = NullParameters(); kwargs...
    )
    u0 = [initialGuess(i) for i in tspan]
    return TwoPointBVProblem(f, bc, u0, (tspan[1], tspan[end]), p; kwargs...)
end

######################## SecondOrderBVProblem ########################

"""
$(TYPEDEF)

Marker for multi-point second-order BVP layouts.

`StandardSecondOrderBVProblem()` identifies second-order BVPs whose boundary
condition is supplied as one residual function over derivative values, state
values, parameters, and mesh points. It is returned by [`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits)
for a `SecondOrderBVProblem` when endpoint residual functions are not used.
"""
struct StandardSecondOrderBVProblem end

"""
$(TYPEDEF)

Marker for two-point second-order BVP layouts.

`TwoPointSecondOrderBVProblem{iip}` identifies second-order BVPs whose boundary
condition is supplied as a pair of endpoint residual functions. The `iip`
parameter records the in-place convention of the associated `DynamicalBVPFunction`
used for type-stable construction.
"""
struct TwoPointSecondOrderBVProblem{iip} end # The iip is needed to make type stable construction easier

"""

Defines a second order BVP problem.
Documentation Page: <https://docs.sciml.ai/DiffEqDocs/stable/types/bvp_types/>

## Mathematical Specification of a second order BVP Problem

To define a second order BVP Problem, you simply need to give the function ``f`` and the initial
condition ``u_0`` which define an ODE:

```math
u'' = \\frac{d^2 u}{dt^2} = f(u', u, p, t)
```

along with an implicit function `bc` which defines the residual equation, where

```math
bc(u', u, p, t) = 0
```

is the manifold on which the solution must live. A common form for this is the
two-point `SecondOrderBVProblem` where the manifold defines the solution at two points:

```math
\\begin{align*}
g(u(t_0), u'(t_0)) &= 0 \\\\
g(u(t_f), u'(t_f)) &= 0
\\end{align*}
```

## Problem Type

### Constructors

```julia
TwoPointSecondOrderBVProblem{isinplace}(f, bc, u0, tspan, p = NullParameters(); kwargs...)
SecondOrderBVProblem{isinplace}(f, bc, u0, tspan, p = NullParameters(); kwargs...)
```

or if we have an initial guess function `initialGuess(p, t)` for the given BVP,
we can pass the initial guess to the problem constructors:

```julia
TwoPointSecondOrderBVProblem{isinplace}(f, bc, initialGuess, tspan, p = NullParameters(); kwargs...)
SecondOrderBVProblem{isinplace}(f, bc, initialGuess, tspan, p = NullParameters(); kwargs...)
```

For any BVP problem type, `bc` must be inplace if `f` is inplace. Otherwise it must be
out-of-place.

If the bvp is a StandardSecondOrderBVProblem (also known as a Multi-Point BV Problem) it must define
either of the following functions

```julia
bc!(residual, du, u, p, t)
residual = bc(du, u, p, t)
```

where `residual` computed from the current `u`. `u` is an array of solution values
where `u[i]` is at time `t[i]`, while `p` are the parameters. For a `TwoPointBVProblem`,
`t = tspan`. For the more general `BVProblem`, `u` can be all of the internal
time points, and for shooting type methods `u=sol` the ODE solution.
Note that all features of the `ODESolution` are present in this form.
In both cases, the size of the residual matches the size of the initial condition.

If the bvp is a `TwoPointSecondOrderBVProblem` then `bc` must be a Tuple `(bca, bcb)` and each of them
must define either of the following sets of functions:

```julia
bca!(resid_a, du_a, u_a, p)
bcb!(resid_b, du_b, u_b, p)
```

or

```julia
resid_a = bca(du_a, u_a, p)
resid_b = bcb(du_b, u_b, p)
```

where `resid_a` and `resid_b` are the residuals at the two endpoints, `u_a` and `u_b` are
the solution values at the two endpoints, `du_a` and `du_b` are the derivative
of solution values at the two endpoints, and `p` are the parameters.


Parameters are optional, and if not given, then a `NullParameters()` singleton
will be used which will throw nice errors if you try to index non-existent
parameters. Any extra keyword arguments are passed on to the solvers. For example,
if you set a `callback` in the problem, then that `callback` will be added in
every solve call.

### Fields

* `f`: The function for the ODE.
* `bc`: The boundary condition function.
* `u0`: The initial condition. Either the initial condition for the ODE as an
  initial value problem, or a `Vector` of values for ``u(t_i)`` for collocation
  methods.
* `tspan`: The timespan for the problem.
* `p`: The parameters for the problem. Defaults to `NullParameters`.
* `lb`: The lower bounds for the solution variables. Defaults to `nothing`.
* `ub`: The upper bounds for the solution variables. Defaults to `nothing`.
* `lcons`: The lower bounds for the constraint residuals. Defaults to `nothing`.
* `ucons`: The upper bounds for the constraint residuals. Defaults to `nothing`.
* Construction layout: Query [`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits) to obtain either
  `StandardSecondOrderBVProblem` or `TwoPointSecondOrderBVProblem`.
* `kwargs`: The keyword arguments passed onto the solves.
"""
struct SecondOrderBVProblem{uType, tType, isinplace, nlls, P, F, LB, UB, LC, UC, PT, K} <:
    AbstractBVProblem{uType, tType, isinplace, nlls}
    f::F
    u0::uType
    tspan::tType
    p::P
    lb::LB
    ub::UB
    lcons::LC
    ucons::UC
    problem_type::PT
    kwargs::K

    @add_kwonly function SecondOrderBVProblem{iip}(
            f::DynamicalBVPFunction{iip, specialize, TP}, u0, tspan,
            p = NullParameters(); lb = nothing, ub = nothing, lcons = nothing,
            ucons = nothing, problem_type = nothing, nlls = nothing,
            kwargs...
        ) where {iip, specialize, TP}
        _u0 = prepare_initial_state(u0)
        _tspan = promote_tspan(tspan)
        warn_paramtype(p)
        prob_type = TP ? TwoPointSecondOrderBVProblem{iip}() :
            StandardSecondOrderBVProblem()

        # Needed to ensure that `problem_type` doesn't get passed in kwargs
        if problem_type === nothing
            problem_type = prob_type
        else
            @assert prob_type === problem_type "This indicates incorrect problem type specification! Users should never pass in `problem_type` kwarg, this exists exclusively for internal use."
        end

        return new{
            typeof(_u0), typeof(_tspan), iip, typeof(nlls), typeof(p), typeof(f),
            typeof(lb), typeof(ub), typeof(lcons), typeof(ucons),
            typeof(problem_type), typeof(kwargs),
        }(
            f, _u0, _tspan, p, lb, ub, lcons, ucons, problem_type, kwargs
        )
    end

    function SecondOrderBVProblem{iip}(
            f, bc, u0, tspan, p = NullParameters(); kwargs...
        ) where {iip}
        return SecondOrderBVProblem(DynamicalBVPFunction{iip}(f, bc), u0, tspan, p; kwargs...)
    end
end

function SecondOrderBVProblem(f, bc, u0, tspan, p = NullParameters(); kwargs...)
    iip = isinplace(f, 5)
    return SecondOrderBVProblem{iip}(
        DynamicalBVPFunction{iip}(f, bc), u0, tspan, p; kwargs...
    )
end

function SecondOrderBVProblem(
        f::DynamicalBVPFunction, u0, tspan, p = NullParameters(); kwargs...
    )
    return SecondOrderBVProblem{isinplace(f)}(f, u0, tspan, p; kwargs...)
end

# This is mostly a fake struct and isn't used anywhere
# But we need it for function calls like TwoPointBVProblem{iip}(...) = ...
"""
    TwoPointDynamicalBVPFunction(f, bc; kwargs...)
    TwoPointDynamicalBVPFunction{iip}(f, bc; kwargs...)

Construct a [`DynamicalBVPFunction`](@ref) for second-order boundary conditions
evaluated separately at the two endpoints. `bc` must contain exactly two
callbacks with the same in-place convention. Out-of-place callbacks have
signatures `bca(dua, ua, p)` and `bcb(dub, ub, p)`; in-place callbacks have
signatures `bca!(resa, dua, ua, p)` and `bcb!(resb, dub, ub, p)` and require
`bcresid_prototype = (resa, resb)`.

All other keywords follow [`DynamicalBVPFunction`](@ref). The returned wrapper
encodes the two-point layout in its type.
"""
struct TwoPointDynamicalBVPFunction{iip} end

@inline function TwoPointDynamicalBVPFunction(args...; kwargs...)
    return DynamicalBVPFunction(args...; kwargs..., twopoint = Val(true))
end
@inline function TwoPointDynamicalBVPFunction{iip}(args...; kwargs...) where {iip}
    return DynamicalBVPFunction{iip}(args...; kwargs..., twopoint = Val(true))
end

function TwoPointSecondOrderBVProblem{iip}(
        f, bc, u0, tspan, p = NullParameters();
        bcresid_prototype = nothing, kwargs...
    ) where {iip}
    return TwoPointSecondOrderBVProblem(
        TwoPointDynamicalBVPFunction{iip}(f, bc; bcresid_prototype), u0, tspan,
        p; kwargs...
    )
end
function TwoPointSecondOrderBVProblem(
        f, bc, u0, tspan, p = NullParameters();
        bcresid_prototype = nothing, kwargs...
    )
    return TwoPointSecondOrderBVProblem(
        TwoPointDynamicalBVPFunction(f, bc; bcresid_prototype), u0, tspan, p;
        kwargs...
    )
end
function TwoPointSecondOrderBVProblem{iip}(
        f::AbstractBVPFunction{iip, twopoint}, u0, tspan,
        p = NullParameters(); kwargs...
    ) where {iip, twopoint}
    @assert twopoint "`TwoPointSecondOrderBVProblem` can only be used with a `TwoPointDynamicalBVPFunction`. Instead of using `DynamicalBVPFunction`, use `TwoPointDynamicalBVPFunction` or pass a kwarg `twopoint=Val(true)` during the construction of the `DynamicalBVPFunction`."
    return SecondOrderBVProblem{iip}(f, u0, tspan, p; kwargs...)
end
function TwoPointSecondOrderBVProblem(
        f::AbstractBVPFunction{iip, twopoint}, u0, tspan,
        p = NullParameters(); kwargs...
    ) where {iip, twopoint}
    @assert twopoint "`TwoPointSecondOrderBVProblem` can only be used with a `TwoPointDynamicalBVPFunction`. Instead of using `DynamicalBVPFunction`, use `TwoPointDynamicalBVPFunction` or pass a kwarg `twopoint=Val(true)` during the construction of the `DynamicalBVPFunction`."
    return SecondOrderBVProblem{iip}(f, u0, tspan, p; kwargs...)
end

# Allow previous timeseries solution
function TwoPointSecondOrderBVProblem(
        f::AbstractODEFunction, bc, sol::T, tspan::Tuple,
        p = NullParameters(); kwargs...
    ) where {T <: AbstractTimeseriesSolution}
    return TwoPointSecondOrderBVProblem(f, bc, sol.u, tspan, p; kwargs...)
end
# Allow initial guess function for the initial guess
function TwoPointSecondOrderBVProblem(
        f::AbstractODEFunction, bc, initialGuess, tspan::AbstractVector,
        p = NullParameters(); kwargs...
    )
    u0 = [initialGuess(i) for i in tspan]
    return TwoPointSecondOrderBVProblem(f, bc, u0, (tspan[1], tspan[end]), p; kwargs...)
end

"""
    BVPAliasSpecifier(;
        alias_p = nothing, alias_f = nothing, alias_u0 = nothing,
        alias_du0 = nothing, alias_tstops = nothing, alias = nothing
    )

Control which BVP problem inputs and solver option arrays may be aliased.

`alias_u0` controls the initial mesh/state guess, `alias_du0` controls an
initial derivative guess when the problem representation has one, `alias_p`
controls the parameter object, `alias_f` controls the BVP function object, and
`alias_tstops` controls the `tstops` vector. A value of `nothing` delegates to
the solver default. Set `alias = true` or `alias = false` to apply the same
policy to all fields.

### Keywords

* `alias_p::Union{Bool, Nothing}`: alias the parameter object.
* `alias_f::Union{Bool, Nothing}`: alias the BVP function object.
* `alias_u0::Union{Bool, Nothing}`: alias the `u0` array.
* `alias_du0::Union{Bool, Nothing}`: alias the `du0` array, when present.
* `alias_tstops::Union{Bool, Nothing}`: alias the `tstops` array.
* `alias::Union{Bool, Nothing}`: set every field of the `BVPAliasSpecifier`.
"""
struct BVPAliasSpecifier{P, F, U0, DU0, TS} <: AbstractAliasSpecifier
    alias_p::Union{Bool, Nothing}
    alias_f::Union{Bool, Nothing}
    alias_u0::Union{Bool, Nothing}
    alias_du0::Union{Bool, Nothing}
    alias_tstops::Union{Bool, Nothing}

    function BVPAliasSpecifier(;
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
        ::BVPAliasSpecifier{P, F, U0, DU0, TS}, s::Symbol
    ) where {P, F, U0, DU0, TS}
    s === :alias_p && return P
    s === :alias_f && return F
    s === :alias_u0 && return U0
    s === :alias_du0 && return DU0
    s === :alias_tstops && return TS
    throw(ArgumentError("BVPAliasSpecifier has no field $s"))
end
Base.propertynames(::BVPAliasSpecifier) =
    (:alias_p, :alias_f, :alias_u0, :alias_du0, :alias_tstops)
