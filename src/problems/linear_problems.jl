"""
    $TYPEDEF

Simple wrapper struct for deprecated `update_A!`, `update_b!` API of `SymbolicLinearInterface`.
"""
struct UpdateABWrapper{A, B} <: Function
    update_A!::A
    update_b!::B
end

function (up::UpdateABWrapper)(A::AbstractMatrix, b::AbstractVector, p)
    up.update_A!(A, p)
    up.update_b!(b, p)
    return (A, b)
end

function (up::UpdateABWrapper)(p)
    A = up.update_A!(p)
    b = up.update_b!(p)
    return (A, b)
end

"""
    SymbolicLinearInterface(; update_Ab, sys, observed, metadata)
    SymbolicLinearInterface(update_A!, update_b!, sys, observed, metadata)

Attach symbolic indexing and parameter-dependent matrix reconstruction to a
[`LinearProblem`](@ref).

# Arguments

- `update_Ab`: A callable that updates mutable `A` and `b` as
  `update_Ab(A, b, p)` or returns replacements as `update_Ab(p) -> (A, b)`.
- `sys`: The symbolic container used by `SymbolicIndexingInterface` and by
  [`get_new_A_b`](@ref) dispatch.
- `observed`: A callable that builds observed-value functions, or `nothing` to delegate to
  `sys`.
- `metadata`: Symbolic-backend metadata not interpreted by SciMLBase.
- `update_A!`, `update_b!`: Legacy separate matrix and right-hand-side update callables.

# Fields

$(TYPEDFIELDS)

# Returns

- `SymbolicLinearInterface`: Metadata stored in a linear problem's `f` field.

# Extension Rules

Symbolic-system packages construct this type and specialize [`get_new_A_b`](@ref) on the
type of `sys`. Consumers must use the documented fields and
`SymbolicIndexingInterface` operations; they must not depend on the concrete type
parameters. New code should use the unified `update_Ab` keyword constructor.

# Example

```julia
update_Ab = (A, b, p) -> (A .= p[1]; b .= p[2]; (A, b))
interface = SciMLBase.SymbolicLinearInterface(;
    update_Ab, sys = :my_system, observed = nothing, metadata = nothing
)
```
"""
@kwdef struct SymbolicLinearInterface{F, S, O, M}
    # the docstrings cannot start with a newline because otherwise the docs
    # builder fragments the list of fields into single-item lists (in TYPEDFIELDS)
    """A function which takes `A`, `b` and the parameter object `p` and updates both `A`
    and `b` in-place. For immutable `A` or `b`, this should only take `p` and return the
    new `(A, b)`. Previously, this API used `update_A!` and `update_b!` as separate functions
    with a similar contract. Supplying these individually is supported, but deprecated."""
    update_Ab::F
    """The symbolic backend for the `LinearProblem`."""
    sys::S
    """A function which when given a symbolic expression returns a function `(u, p)`
    that computes the expression."""
    observed::O
    """Arbitrary metadata useful for the symbolic backend."""
    metadata::M
end

# Separate `update_A!` and `update_b!` are deprecated in favor of a unified `update_Ab`.
function SymbolicLinearInterface(update_A!, update_b!, sys, observed, metadata)
    return SymbolicLinearInterface(;
        update_Ab = UpdateABWrapper(update_A!, update_b!), sys, observed, metadata
    )
end

@inline function Base.getproperty(sli::SymbolicLinearInterface, name::Symbol)
    if name === :update_A!
        return getfield(sli, :update_Ab).update_A!
    elseif name === :update_b!
        return getfield(sli, :update_Ab).update_b!
    else
        return getfield(sli, name)
    end
end

__has_sys(::SymbolicLinearInterface) = true
has_sys(::SymbolicLinearInterface) = true

SymbolicIndexingInterface.symbolic_container(sli::SymbolicLinearInterface) = sli.sys

function SymbolicIndexingInterface.observed(fn::SymbolicLinearInterface, sym)
    return if fn.observed !== nothing
        fn.observed(sym)
    elseif fn.sys !== nothing
        SymbolicIndexingInterface.observed(fn.sys, sym)
    else
        error("This `LinearProblem` does not support computing observed quantities.")
    end
end

"""

Defines a linear system problem.
Documentation Page: <https://docs.sciml.ai/LinearSolve/stable/basics/LinearProblem/>

## Mathematical Specification of a Linear Problem

### Concrete `LinearProblem`

To define a `LinearProblem`, you simply need to give the `AbstractMatrix` ``A``
and an `AbstractVector` ``b`` which defines the linear system:

```math
Au = b
```

### Matrix-Free LinearProblem

For matrix-free versions, the specification of the problem is given by an
operator `A(u,p,t)` which computes `A*u`, or in-place as `A(du,u,p,t)`. These
are specified via the `AbstractSciMLOperator` interface. For more details, see
the [SciMLBase Documentation](https://docs.sciml.ai/SciMLBase/stable/).

Note that matrix-free versions of LinearProblem definitions are not compatible
with all solvers. To check a solver for compatibility, use the function
`needs_concrete_A(alg::AbstractLinearAlgorithm)`.

## Problem Type

### Constructors

Optionally, an initial guess ``u₀`` can be supplied which is used for iterative
methods.

```julia
LinearProblem{isinplace}(A, b, p = NullParameters(); u0 = nothing, kwargs...)
LinearProblem(f::AbstractSciMLOperator, b, p = NullParameters(); u0 = nothing, kwargs...)
```

`isinplace` optionally sets whether the function is in-place or not, i.e. whether
the solvers are allowed to mutate. By default this is true for `AbstractMatrix`,
and for `AbstractSciMLOperator`s it matches the choice of the operator definition.

Parameters are optional, and if not given, then a `NullParameters()` singleton
will be used, which will throw nice errors if you try to index non-existent
parameters. Any extra keyword arguments are passed on to the solvers.

### Fields

* `A`: The representation of the linear operator.
* `b`: The right-hand side of the linear system.
* `p`: The parameters for the problem. Defaults to `NullParameters`. Currently unused.
* `u0`: The initial condition used by iterative solvers.
* `symbolic_interface`: An instance of `SymbolicLinearInterface` if the problem was
  generated by a symbolic backend.
* `kwargs`: The keyword arguments passed on to the solvers.
"""
struct LinearProblem{
        uType, isinplace, F, bType, P, I <: Union{SymbolicLinearInterface, Nothing}, K,
    } <:
    AbstractLinearProblem{bType, isinplace}
    A::F
    b::bType
    u0::uType
    p::P
    f::I
    kwargs::K
    @add_kwonly function LinearProblem{iip}(
            A, b, p = NullParameters(); u0 = nothing,
            f = nothing, kwargs...
        ) where {iip}
        warn_paramtype(p)
        new{typeof(u0), iip, typeof(A), typeof(b), typeof(p), typeof(f), typeof(kwargs)}(
            A, b, u0, p,
            f, kwargs
        )
    end
end

function LinearProblem(A, b, args...; kwargs...)
    return if A isa AbstractArray
        LinearProblem{true}(A, b, args...; kwargs...)
    elseif A isa Number
        LinearProblem{false}(A, b, args...; kwargs...)
    elseif A isa AbstractSciMLOperator
        # `isinplace` reflects on the operator's call methods, which infers as
        # `Union{Missing, Bool}` and makes the whole constructor infer to `Any`.
        # Every `AbstractSciMLOperator` defines the 4-arg in-place call, so this
        # is the value the reflection already computes -- just statically.
        LinearProblem{true}(A, b, args...; kwargs...)
    else
        LinearProblem{isinplace(A, 4)}(A, b, args...; kwargs...)
    end
end

SymbolicIndexingInterface.symbolic_container(prob::LinearProblem) = prob.f
SymbolicIndexingInterface.state_values(prob::LinearProblem) = prob.u0
SymbolicIndexingInterface.parameter_values(prob::LinearProblem) = prob.p
SymbolicIndexingInterface.is_time_dependent(::LinearProblem) = false
function SymbolicIndexingInterface.set_parameter!(
        valp::LinearProblem{A, B, C, D, E, <:SymbolicLinearInterface},
        val, idx
    ) where {A, B, C, D, E}
    set_parameter!(parameter_values(valp), val, idx)
    valp.f.update_Ab(valp.A, valp.b, valp.p)
    return nothing
end

"""
    LinearAliasSpecifier(; alias_A = nothing, alias_b = nothing, alias = nothing)

Control which `LinearProblem` inputs a solver may alias.

`alias_A` controls whether the linear operator or matrix `A` may be stored by
reference, and `alias_b` controls whether the right-hand side `b` may be stored
by reference. A value of `nothing` delegates to the solver default. Set
`alias = true` or `alias = false` to apply the same policy to both fields.

### Keywords

* `alias_A::Union{Bool, Nothing}`: alias the `A` array.
* `alias_b::Union{Bool, Nothing}`: alias the `b` array.
* `alias::Union{Bool, Nothing}`: set every field of the `LinearAliasSpecifier`.
"""
struct LinearAliasSpecifier{A, B} <: AbstractAliasSpecifier
    alias_A::Union{Bool, Nothing}
    alias_b::Union{Bool, Nothing}

    function LinearAliasSpecifier(; alias_A = nothing, alias_b = nothing, alias = nothing)
        return if alias == true
            new{true, true}(true, true)
        elseif alias == false
            new{false, false}(false, false)
        elseif isnothing(alias)
            flags = _alias_flags(alias_A, alias_b)
            new{flags...}(flags...)
        end
    end
end

function Base.getproperty(::LinearAliasSpecifier{A, B}, s::Symbol) where {A, B}
    s === :alias_A && return A
    s === :alias_b && return B
    throw(ArgumentError("LinearAliasSpecifier has no field $s"))
end
Base.propertynames(::LinearAliasSpecifier) = (:alias_A, :alias_b)
