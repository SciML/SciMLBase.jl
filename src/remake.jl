@generated function struct_as_namedtuple(st)
    A = (Expr(:(=), n, :(st.$n)) for n in setdiff(fieldnames(st), (:kwargs,)))
    return Expr(:tuple, A...)
end

@generated function _without_args(nt::NamedTuple{names}) where {names}
    kept = Tuple(filter(!=(:args), names))
    values = [:(nt.$name) for name in kept]
    return :(NamedTuple{$kept}(($(values...),)))
end

function remaker_of(prob::T) where {T <: AbstractSciMLProblem}
    return parameterless_type(T){isinplace(prob)}
end
remaker_of(alg::T) where {T} = parameterless_type(T)

# Define `remaker_of` for the types that does not (make sense to)
# implement `isinplace` trait:
for T in [
        NoiseProblem,
        SplitFunction,  # TODO: use isinplace path for type-stability
        TwoPointBVPFunction,    # EnsembleProblem,
    ]
    @eval remaker_of(::$T) = $T
end

"""
    remake(thing; <keyword arguments>)

Re-construct `thing` with new field values specified by the keyword
arguments.
"""
function remake(thing; kwargs...)
    return _remake_internal(thing; kwargs...)
end

function _remake_internal(thing; kwargs...)
    T = remaker_of(thing)
    named_thing = struct_as_namedtuple(thing)
    return if :kwargs ∈ fieldnames(typeof(thing))
        if :args ∈ fieldnames(typeof(thing))
            named_thing = _without_args(named_thing)
            if :args ∉ keys(kwargs)
                k = _without_args(named_thing)
                if :kwargs ∉ keys(kwargs)
                    T(; named_thing..., thing.kwargs..., kwargs...)
                else
                    T(; named_thing..., kwargs[:kwargs]...)
                end
            else
                kwargs2 = _without_args((; kwargs...))
                if :kwargs ∉ keys(kwargs)
                    T(kwargs[:args]...; named_thing..., thing.kwargs..., kwargs2...)
                else
                    T(kwargs[:args]...; named_thing..., kwargs2[:kwargs]...)
                end
            end
        else
            if :kwargs ∉ keys(kwargs)
                T(; named_thing..., thing.kwargs..., kwargs...)
            else
                T(; named_thing..., kwargs[:kwargs]...)
            end
        end
    else
        T(; named_thing..., kwargs...)
    end
end

function isrecompile(prob::ODEProblem{iip}) where {iip}
    return (prob.f isa ODEFunction) ? !isfunctionwrapper(prob.f.f) : true
end

"""
    remake(
        prob::AbstractSciMLProblem; u0 = missing, p = missing,
        interpret_symbolicmap = true, use_defaults = false, kwargs...
    )

Construct a problem of the same family as `prob`, replacing the supplied fields and
preserving all other problem data. Extra keyword arguments are forwarded to the
problem-family-specific remake implementation.

When `u0` or `p` is a symbolic map and `prob` has an associated symbolic system,
explicit entries take precedence. Missing entries with symbolic-expression defaults
use those expressions so dependent values remain consistent. Other missing entries
retain their values from `prob` unless `use_defaults = true`, in which case available
numeric system defaults are preferred. `use_defaults` is meaningful only when an
explicit symbolic map is supplied for a problem with an associated system.

Set `interpret_symbolicmap = false` to use a pair-valued `p` directly instead of
interpreting it as a symbolic parameter map. Pair-valued `u0` is still interpreted as
a symbolic state map. Non-symbolic `u0` and `p` values are used directly.
"""
function remake(
        prob::AbstractSciMLProblem; u0 = missing,
        p = missing, interpret_symbolicmap = true, use_defaults = false, kwargs...
    )
    u0, p = updated_u0_p(prob, u0, p; interpret_symbolicmap, use_defaults)
    return _remake_internal(prob; kwargs..., u0, p)
end

function remake(
        prob::AbstractIntervalNonlinearProblem; p = missing,
        interpret_symbolicmap = true, use_defaults = false, kwargs...
    )
    _, p = updated_u0_p(prob, [], p; interpret_symbolicmap, use_defaults)
    return _remake_internal(prob; kwargs..., p)
end

function remake(prob::AbstractNoiseProblem; kwargs...)
    return _remake_internal(prob; kwargs...)
end

function remake(
        prob::AbstractIntegralProblem; p = missing, interpret_symbolicmap = true, use_defaults = false, kwargs...
    )
    _, p = updated_u0_p(prob, nothing, p; interpret_symbolicmap, use_defaults)
    return _remake_internal(prob; kwargs..., p)
end

"""
    _has_type_erased_params(::Type{T}) -> Bool where {T <: AbstractSciMLFunction}

Check if the type `T` of an `AbstractSciMLFunction` has any type-erased (abstract) type
parameters beyond `iip` and `specialize`. Returns `true` if any field type parameter (index
3 and beyond) is not a concrete type (`isconcretetype` returns false), indicating that type
erasure was applied (e.g. by `promote_f` for AutoSpecialize compilation caching).
"""
@generated function _has_type_erased_params(::Type{T}) where {T <: AbstractSciMLFunction}
    params = T.parameters
    for i in 3:length(params)
        p = params[i]
        if !isconcretetype(p)
            return true
        end
    end
    return false
end

"""
    _reconstruct_as_type(::Type{TargetType}, source::SourceType) -> TargetType

where `TargetType <: AbstractSciMLFunction` and
`SourceType <: AbstractSciMLFunction`.

Reconstruct `source` preserving the non-concrete (erased) type parameters from
`TargetType` while using `source`'s actual concrete types for all other parameters.

Used to preserve type erasure from `promote_f`/`unwrapped_f` for AutoSpecialize:
the keyword constructor in `remake` narrows abstract type parameters back to concrete
types, and this function restores the erased type parameters (e.g. `Union{Nothing,
OverrideInitData}` for initialization_data) while allowing concrete field types
(like the function `f`) to change freely.
"""
@generated function _reconstruct_as_type(
        ::Type{TargetType}, source::SourceType
    ) where {TargetType <: AbstractSciMLFunction, SourceType <: AbstractSciMLFunction}
    target_params = collect(TargetType.parameters)
    source_params = collect(SourceType.parameters)

    # For erased (non-concrete) type parameters at index >= 3, keep the target's
    # abstract type. For all other parameters, use the source's actual type.
    mixed_params = similar(target_params, Any)
    for i in eachindex(target_params)
        if i >= 3 && !isconcretetype(target_params[i])
            mixed_params[i] = target_params[i]
        else
            mixed_params[i] = source_params[i]
        end
    end

    MixedType = TargetType.name.wrapper{mixed_params...}
    nf = fieldcount(MixedType)
    field_exprs = [:(getfield(source, $i)) for i in 1:nf]
    return :($(MixedType)($(field_exprs...)))
end

"""
    widen_bounded_type_params(f::AbstractSciMLFunction) -> AbstractSciMLFunction

Widen all bounded type parameters of an `AbstractSciMLFunction` to their upper bounds.

For example, an `ODEFunction` has `ID <: Union{Nothing, OverrideInitData}` and
`NLP <: Union{Nothing, ODENLStepData}`. This function replaces the concrete types of
those parameters with `Union{Nothing, OverrideInitData}` and `Union{Nothing, ODENLStepData}`
respectively, while leaving all unbounded (`<: Any`) type parameters concrete.

This ensures that all AutoSpecialize instances of a function type share the same type
regardless of model-specific details (e.g. initialization functions), preventing
recompilation of `promote_f` and solver code for each model.

# Arguments

- `f`: A concrete SciML function wrapper.

# Returns

- A reconstruction of `f` with the same field values and with bounded type parameters
  replaced by their declared upper bounds. Unbounded parameters remain concrete.

# Developer Interface

Symbolic-system packages may call this after attaching model-specific initialization or
nonlinear-stage metadata to a function that uses `AutoSpecialize`. Callers must treat the
returned wrapper as immutable metadata reconstruction and must not depend on its exact
concrete type parameters.

# Example

```julia
f = ODEFunction{false, AutoSpecialize}((u, p, t) -> u)
widened = SciMLBase.widen_bounded_type_params(f)
SciMLBase.isinplace(widened)
```
"""
@generated function widen_bounded_type_params(f::F) where {F <: AbstractSciMLFunction}
    # Walk the UnionAll chain to collect TypeVars and their upper bounds
    wrapper = F.name.wrapper
    typevars = TypeVar[]
    body = wrapper
    while body isa UnionAll
        push!(typevars, body.var)
        body = body.body
    end

    params = collect(F.parameters)
    new_params = similar(params, Any)
    for i in eachindex(params)
        if i <= length(typevars) && typevars[i].ub !== Any
            new_params[i] = typevars[i].ub
        else
            new_params[i] = params[i]
        end
    end

    NewType = wrapper{new_params...}
    nf = fieldcount(NewType)
    field_exprs = [:(getfield(f, $i)) for i in 1:nf]
    return :($(NewType)($(field_exprs...)))
end

"""
    $(TYPEDSIGNATURES)

A utility function which merges two `NamedTuple`s `a` and `b`, assuming that the
keys of `a` are a subset of those of `b`. Values in `b` take priority over those
in `a`, except if they are `nothing`. Keys not present in `a` are assumed to have
a value of `nothing`.
"""
function _similar_namedtuple_merge_ignore_nothing(a::NamedTuple, b::NamedTuple)
    ks = fieldnames(typeof(b))
    return NamedTuple{ks}(
        ntuple(Val(length(ks))) do i
            something(get(b, ks[i], nothing), get(a, ks[i], nothing), Some(nothing))
        end
    )
end

"""
    remake(func::AbstractSciMLFunction; f = missing, g = missing, f2 = missing, kwargs...)

`remake` the given `func`. Return an `AbstractSciMLFunction` of the same kind, `isinplace` and
`specialization` as `func`. Retain the properties of `func`, except those that are overridden
by keyword arguments. For stochastic functions (e.g. `SDEFunction`) the `g` keyword argument
is used to override `func.g`. For split functions (e.g. `SplitFunction`) the `f2` keyword
argument is used to override `func.f2`, and `f` is used for `func.f1`. If
`f isa AbstractSciMLFunction` and `func` is not a split function, properties of `f` will
override those of `func` (but not ones provided via keyword arguments). Properties of `f` that
are `nothing` will fall back to those in `func` (unless provided via keyword arguments). If
`f` is a different type of `AbstractSciMLFunction` from `func`, the returned function will be
of the kind of `f` unless `func` is a split function. If `func` is a split function, `f` and
`f2` will be wrapped in the appropriate `AbstractSciMLFunction` type with the same `isinplace`
and `specialization` as `func`.
"""
function remake(
        func::AbstractSciMLFunction; f = missing, g = missing, f2 = missing, kwargs...
    )
    # retain iip and spec of original function
    iip = isinplace(func)
    spec = specialization(func)
    # retain properties of original function
    props = getproperties(func)
    forig = f

    if func isa DynamicalODEFunction
        # Dynamical function containers retain their kind, iip, and specialization.
        # An explicit `f` replaces the first function instead of the whole container.
        T = parameterless_type(func)
        if f === missing
            f = func.f1
        elseif f isa DynamicalODEFunction
            isinplace(f) == iip || throw(
                ArgumentError(
                    "a replacement DynamicalODEFunction must have the same in-place " *
                        "convention as the original function"
                )
            )
            replacement_props = getproperties(f)
            if _is_absent_dynamical_component(f.f2)
                replacement_props = merge(replacement_props, (; f2 = nothing))
            end
            props = _similar_namedtuple_merge_ignore_nothing(props, replacement_props)
            f = f.f1
        end
    elseif f === missing || is_split_function(func)
        # if no `f` is provided, create the same type of SciMLFunction
        T = parameterless_type(func)
        f = isdefined(func, :f) ? func.f : func.f1
    elseif f isa AbstractSciMLFunction
        iip = isinplace(f)
        spec = specialization(f)
        # if `f` is a SciMLFunction, create that type
        T = parameterless_type(f)
        # properties of `f` take priority over those in the existing `func`
        # ignore properties of `f` which are `nothing` but present in `func`
        props = _similar_namedtuple_merge_ignore_nothing(props, getproperties(f))
        f = isdefined(f, :f) ? f.f : f.f1
    else
        # if `f` is provided but not a SciMLFunction, create the same type
        T = parameterless_type(func)
    end

    props = @delete props.f
    props = @delete props.f1

    if is_split_function(T)
        # `f1` and `f2` are wrapped in another SciMLFunction, unless they're
        # already wrapped in the appropriate type or are an `AbstractSciMLOperator`
        if func isa DynamicalODEFunction
            f = _remake_dynamical_component(func.f1, f, typeof(func))
        elseif !(f isa Union{AbstractSciMLOperator, split_function_f_wrapper(T)})
            f = split_function_f_wrapper(T){iip, spec}(f)
        end
        if hasproperty(func, :f2)
            # For SplitFunction
            # we don't do the same thing as `g`, because for SDEs `g` is
            # stored in the problem as well, whereas for Split ODEs etc
            # f2 is a part of the function. Thus, if the user provides
            # a SciMLFunction for `f` which contains `f2` we use that.
            f2 = coalesce(f2, get(props, :f2, missing), func.f2)
            if func isa DynamicalODEFunction
                f2 = _remake_dynamical_component(func.f2, f2, typeof(func))
            elseif !(f2 isa Union{AbstractSciMLOperator, split_function_f_wrapper(T)})
                f2 = split_function_f_wrapper(T){iip, spec}(f2)
            end

            props = @delete props.f2

            if !ismissing(forig) && hasproperty(forig, :_func_cache)
                props = @delete props._func_cache
                props = @insert props._func_cache = forig._func_cache
            end

            args = (f, f2)
        else
            args = (f,)
        end
    else
        args = (f,)
    end
    if isdefined(func, :g)
        # For SDEs/SDDEs where `g` is not a keyword
        g = coalesce(g, func.g)
        props = @delete props.g
        args = (args..., g)
    end
    result = T{iip, spec}(args...; props..., kwargs...)
    # Keyword construction narrows field types. Put erasure back from the original,
    # or from the replacement: `get_concrete_problem` passes `f = promoted_f`, and
    # that function can carry erasure the original does not. Skip that restore only
    # when both are already-wrapped `AutoDespecialize` functions. That is a second
    # concretization. The first DAE concretization is a wrapped replacement of a
    # function that is not yet wrapped, and its widened bounds have to stay.
    # `_has_type_erased_params` is `@generated` and drops out for a fully concrete type.
    if _has_type_erased_params(typeof(func))
        return _reconstruct_as_type(typeof(func), result)
    elseif !(result isa DynamicalODEFunction) && forig isa AbstractSciMLFunction &&
            _has_type_erased_params(typeof(forig)) &&
            _adopt_replacement_type_erasure(func, forig)
        return _reconstruct_as_type(typeof(forig), result)
    end
    return result
end

# A re-concretized `AutoDespecialize` function is already wrapped, and so is the
# widened function `promote_f` returns for it. Other replacements keep their erasure.
function _adopt_replacement_type_erasure(func, replacement)
    return !(
        _wrapped_autodespecialize(func) && _wrapped_autodespecialize(replacement)
    )
end

function _wrapped_autodespecialize(f)
    return specialization(f) === AutoDespecialize &&
        hasfield(typeof(f), :f) &&
        getfield(f, :f) isa FunctionWrappersWrappers.FunctionWrappersWrapper
end

_dynamical_component_function(f::ODEFunction) = unwrapped_f(f.f)
_dynamical_component_function(f) = unwrapped_f(f)
_is_absent_dynamical_component(f) = _dynamical_component_function(f) === nothing

function _dynamical_oop_wrapper_template(
        args::A, output::R
    ) where {N, A <: NTuple{N, Any}, R}
    # This callable is never invoked. Keeping it independent of `output` lets the
    # compiler materialize the wrapper type after the actual callable was erased.
    return FunctionWrappersWrappers.FunctionWrappersWrapper(
        Returns(nothing), (A, NTuple{N, Any}), (R, Any);
        cache = FunctionWrappersWrappers.NoCache(),
        policy = FunctionWrappersWrappers.Strict()
    )
end

function _dynamical_iip_wrapper_template(args::A) where {N, A <: NTuple{N, Any}}
    return FunctionWrappersWrappers.FunctionWrappersWrapper(
        Returns(nothing), (A, NTuple{N, Any}), (Nothing, Nothing);
        cache = FunctionWrappersWrappers.NoCache(),
        policy = FunctionWrappersWrappers.Strict()
    )
end

_dynamical_wrapper_typeassert(actual, ::T) where {T} = actual::T

function _dynamical_component_properties(original, replacement)
    props = if original isa ODEFunction && replacement isa ODEFunction
        _similar_namedtuple_merge_ignore_nothing(
            getproperties(original), getproperties(replacement)
        )
    elseif replacement isa ODEFunction
        getproperties(replacement)
    elseif original isa ODEFunction
        getproperties(original)
    else
        (; f = replacement)
    end
    return @delete props.f
end

function _dynamical_component_erasure_source(original, replacement)
    if replacement isa ODEFunction && _has_type_erased_params(typeof(replacement))
        return replacement
    elseif original isa ODEFunction && _has_type_erased_params(typeof(original))
        return original
    end
    return nothing
end

function _remake_dynamical_component(
        original, replacement, ::Type{<:DynamicalODEFunction{iip, spec}}
    ) where {iip, spec}
    if replacement === original &&
            replacement isa Union{AbstractSciMLOperator, ODEFunction{iip, spec}}
        return replacement
    elseif replacement isa AbstractSciMLOperator
        return replacement
    elseif replacement isa ODEFunction
        isinplace(replacement) == iip || throw(
            ArgumentError(
                "a replacement ODEFunction component must have the same in-place " *
                    "convention as its DynamicalODEFunction container"
            )
        )
    end

    props = _dynamical_component_properties(original, replacement)
    callable = if spec === FunctionWrapperSpecialize && replacement isa ODEFunction &&
            replacement.f isa FunctionWrappersWrappers.FunctionWrappersWrapper
        replacement.f
    else
        _dynamical_component_function(replacement)
    end
    result = ODEFunction{iip, spec}(callable; props...)

    erasure_source = _dynamical_component_erasure_source(original, replacement)
    if erasure_source isa ODEFunction
        return _reconstruct_as_type(typeof(erasure_source), result)
    end
    return result
end

function _rebuild_dynamical_function(
        original::DynamicalODEFunction, f1, f2, ::Type{spec}
    ) where {spec}
    props = getproperties(original)
    props = @delete props.f1
    props = @delete props.f2
    result = DynamicalODEFunction{isinplace(original), spec}(f1, f2; props...)
    if _has_type_erased_params(typeof(original))
        return _reconstruct_as_type(typeof(original), result)
    end
    return result
end

function _wrap_dynamical_oop(
        @nospecialize(f), args::A, output::R
    ) where {N, A <: NTuple{N, Any}, R}
    template = _dynamical_oop_wrapper_template(args, output)
    wrapped = FunctionWrappersWrappers.FunctionWrappersWrapper(
        f, (A, NTuple{N, Any}), (R, Any);
        cache = FunctionWrappersWrappers.NoCache(),
        policy = FunctionWrappersWrappers.Strict()
    )
    return _dynamical_wrapper_typeassert(wrapped, template)
end

function _wrap_dynamical_iip(
        @nospecialize(f), args::A
    ) where {N, A <: NTuple{N, Any}}
    void_f = Void(f)
    template = _dynamical_iip_wrapper_template(args)
    wrapped = FunctionWrappersWrappers.FunctionWrappersWrapper(
        void_f, (A, NTuple{N, Any}), (Nothing, Nothing);
        cache = FunctionWrappersWrappers.NoCache(),
        policy = FunctionWrappersWrappers.Strict()
    )
    return _dynamical_wrapper_typeassert(wrapped, template)
end

function _functionwrapper_specialize_dynamical_component(
        original, replacement, args, output, ::Val{iip}
    ) where {iip}
    if replacement isa ODEFunction
        isinplace(replacement) == iip || throw(
            ArgumentError(
                "a DynamicalODEFunction component must have the same in-place " *
                    "convention as its container"
            )
        )
    end

    raw = _dynamical_component_function(replacement)
    wrapped = if iip
        _wrap_dynamical_iip(raw, args)
    else
        _wrap_dynamical_oop(raw, args, output)
    end
    props = _dynamical_component_properties(original, replacement)
    result = ODEFunction{iip, FunctionWrapperSpecialize}(wrapped; props...)
    erasure_source = _dynamical_component_erasure_source(original, replacement)
    if erasure_source isa ODEFunction
        return _reconstruct_as_type(typeof(erasure_source), result)
    end
    return result
end

function _functionwrapper_specialize_dynamical_replacement(
        original::DynamicalODEFunction{iip}, replacement, u0, p, t
    ) where {iip}
    v, u = u0.x
    if replacement isa DynamicalODEFunction
        isinplace(replacement) == iip || throw(
            ArgumentError(
                "a replacement DynamicalODEFunction must have the same in-place " *
                    "convention as the original function"
            )
        )
        replacement_f1 = replacement.f1
        replacement_f2 = if _is_absent_dynamical_component(replacement.f2)
            original.f2
        else
            replacement.f2
        end
        metadata_source = replacement
    else
        replacement_f1 = replacement
        replacement_f2 = original.f2
        metadata_source = original
    end

    if iip
        f1 = _functionwrapper_specialize_dynamical_component(
            original.f1, replacement_f1, (v, v, u, p, t), v, Val(true)
        )
        f2 = _functionwrapper_specialize_dynamical_component(
            original.f2, replacement_f2, (u, v, u, p, t), u, Val(true)
        )
    else
        args = (v, u, p, t)
        f1 = _functionwrapper_specialize_dynamical_component(
            original.f1, replacement_f1, args, v, Val(false)
        )
        f2 = _functionwrapper_specialize_dynamical_component(
            original.f2, replacement_f2, args, u, Val(false)
        )
    end
    return _rebuild_dynamical_function(
        metadata_source, f1, f2, FunctionWrapperSpecialize
    )
end

function _functionwrapper_specialize_dynamical(
        f::DynamicalODEFunction, u0, p, t
    )
    return _functionwrapper_specialize_dynamical_replacement(f, f, u0, p, t)
end

function _remake_functionwrapper_dynamical(
        original::DynamicalODEFunction, replacement, initialization_data, u0, p, t
    )
    prepared = _functionwrapper_specialize_dynamical_replacement(
        original, replacement, u0, p, t
    )
    return remake(original; f = prepared, initialization_data)
end

"""
    remake(
        prob::ODEProblem; f = missing, u0 = missing, tspan = missing,
        p = missing, kwargs = missing, _kwargs...
    )

Remake the given `ODEProblem`.
If `u0` or `p` are given as symbolic maps `ModelingToolkit.jl` has to be loaded.
"""
function remake(prob::ODEProblem; kwargs...)
    return _remake_odeproblem(prob; kwargs...)
end

function _remake_odeproblem(
        prob::ODEProblem; f = missing,
        u0 = missing,
        tspan = missing,
        p = missing,
        kwargs = missing,
        interpret_symbolicmap = true,
        build_initializeprob = Val{true},
        use_defaults = false,
        lazy_initialization = nothing,
        _kwargs...
    )
    if tspan === missing
        tspan = prob.tspan
    end

    newu0, newp = updated_u0_p(prob, u0, p, tspan[1]; interpret_symbolicmap, use_defaults)

    iip = isinplace(prob)

    if build_initializeprob == Val{true} || build_initializeprob == true
        if prob.f isa DynamicalODEFunction
            full_replacement = f isa DynamicalODEFunction
            initialization_sys = if full_replacement && f.sys !== nothing
                f.sys
            else
                prob.f.sys
            end
            initialization_source = if full_replacement && has_initialization_data(f)
                f
            else
                prob.f
            end
            initialization_data = remake_initialization_data(
                initialization_sys, initialization_source, u0, tspan[1], p, newu0,
                newp
            )
        elseif f !== missing && has_initialization_data(f)
            initialization_data = remake_initialization_data(
                prob.f.sys, f, u0, tspan[1], p, newu0, newp
            )
        else
            initialization_data = remake_initialization_data(
                prob.f.sys, prob.f, u0, tspan[1], p, newu0, newp
            )
        end
    else
        initialization_data = nothing
    end

    f = coalesce(f, prob.f)
    f = if prob.f isa DynamicalODEFunction &&
            specialization(prob.f) === FunctionWrapperSpecialize
        ptspan = promote_tspan(tspan)
        _remake_functionwrapper_dynamical(
            prob.f, f, initialization_data, newu0, newp, ptspan[1]
        )
    else
        remake(prob.f; f, initialization_data)
    end

    if specialization(f) === FunctionWrapperSpecialize &&
            !(f isa DynamicalODEFunction)
        ptspan = promote_tspan(tspan)
        if iip
            f = remake(
                f; f = wrapfun_iip(unwrapped_f(f.f), (newu0, newu0, newp, ptspan[1]))
            )
        else
            f = remake(
                f; f = wrapfun_oop(unwrapped_f(f.f), (newu0, newp, ptspan[1]))
            )
        end
    end

    prob = if kwargs === missing
        # Splat as NamedTuples (not the `Pairs` directly) to keep the lowered
        # kwarg merges off the invalidation-prone `merge(::Any, ::Pairs)` path.
        ODEProblem{iip}(
            f, newu0, tspan, newp, prob.problem_type;
            (values(prob.kwargs)::NamedTuple)..., (values(_kwargs)::NamedTuple)...
        )
    else
        ODEProblem{iip}(f, newu0, tspan, newp, prob.problem_type; kwargs...)
    end

    u0, p = maybe_eager_initialize_problem(prob, initialization_data, lazy_initialization)
    @reset prob.u0 = u0
    @reset prob.p = p
    if prob.f isa DynamicalODEFunction &&
            specialization(prob.f) === FunctionWrapperSpecialize
        ptspan = promote_tspan(prob.tspan)
        @reset prob.f = _functionwrapper_specialize_dynamical(
            prob.f, prob.u0, prob.p, ptspan[1]
        )
    end

    return prob
end

"""
    remake(
        prob::DynamicalODEProblem; f = missing, v0 = missing, u0 = missing,
        tspan = missing, p = missing, kwargs = missing, _kwargs...
    )

Remake the given `DynamicalODEProblem`.
`u0 = ArrayPartition(v0, u0)` remains supported as a full-state replacement when `v0`
is omitted. Pair-valued symbolic state maps are forwarded to the standard `ODEProblem`
remake machinery; component overrides must otherwise be concrete values.
"""
function remake(
        prob::ODEProblem{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:DynamicalODEProblem};
        v0 = missing,
        u0 = missing,
        kwargs...
    )
    u0 = _partitioned_initial_values(prob, v0, u0)
    return _remake_odeproblem(prob; u0, kwargs...)
end

"""
    remake(
        prob::SecondOrderODEProblem; f = missing, du0 = missing, u0 = missing,
        tspan = missing, p = missing, kwargs = missing, _kwargs...
    )

Remake the given `SecondOrderODEProblem`.
`u0 = ArrayPartition(du0, u0)` remains supported as a full-state replacement when `du0`
is omitted. Pair-valued symbolic state maps are forwarded to the standard `ODEProblem`
remake machinery; component overrides must otherwise be concrete values.
"""
function remake(
        prob::ODEProblem{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:SecondOrderODEProblem};
        du0 = missing,
        u0 = missing,
        kwargs...
    )
    u0 = _partitioned_initial_values(prob, du0, u0)
    return _remake_odeproblem(prob; u0, kwargs...)
end

_is_pair_map(::Missing) = false
_is_pair_map(value) = eltype(value) !== Union{} && eltype(value) <: Pair

function _partitioned_initial_values(prob, first, second)
    if first === missing
        if second === missing || second isa ArrayPartition || _is_pair_map(second)
            return second
        end
        return ArrayPartition(state_values(prob).x[1], second)
    end

    first_is_map = _is_pair_map(first)
    second_is_map = _is_pair_map(second)
    if first_is_map || second_is_map
        if first_is_map && second === missing
            return first
        elseif first_is_map && second_is_map
            return [collect(first); collect(second)]
        end
        throw(
            ArgumentError(
                "symbolic state maps cannot be mixed with concrete component overrides"
            )
        )
    end

    second = second === missing ? state_values(prob).x[2] : second
    return ArrayPartition(first, second)
end

function SciMLBase.remake(
        prob::AbstractDynamicOptProblem; f = missing,
        u0 = missing,
        tspan = missing,
        p = missing,
        wrapped_model = missing,
        kwargs = missing,
        interpret_symbolicmap = true,
        use_defaults = false,
        lazy_initialization = nothing,
        _kwargs...
    )

    if tspan === missing
        tspan = prob.tspan
    end

    newu0, newp = updated_u0_p(prob, u0, p, tspan[1]; interpret_symbolicmap, use_defaults)

    f = coalesce(f, prob.f)
    wrapped_model = coalesce(wrapped_model, prob.wrapped_model)

    T = parameterless_type(typeof(prob))

    prob = if kwargs === missing
        # Splat as NamedTuples to stay off the `merge(::Any, ::Pairs)` invalidation path.
        T(f, newu0, tspan, newp, wrapped_model; (values(prob.kwargs)::NamedTuple)..., (values(_kwargs)::NamedTuple)...)
    else
        T(f, newu0, tspan, newp, wrapped_model; kwargs...)
    end

    u0, p = maybe_eager_initialize_problem(prob, nothing, lazy_initialization)

    @reset prob.u0 = u0
    @reset prob.p = p

    return prob
end

"""
    RemakeInitializationDataContext()

Context passed to [`remake_initialization_data`](@ref).

The context currently has no fields. It reserves a positional extension point so future
context can be added without changing the symbolic-remake dispatch shape. Extensions must
accept the context argument and must not dispatch on undocumented implementation details.
"""
struct RemakeInitializationDataContext end

"""
    remake_initialization_data(
            sys, scimlfn, u0, t0, p, newu0, newp,
            ctx = RemakeInitializationDataContext()
        ) -> initialization_data

Recreate a SciML function's initialization data after symbolic `remake` changes state or
parameters.

# Arguments

- `sys`: The symbolic system associated with `scimlfn`; this is the primary extension
  dispatch argument.
- `scimlfn`: The SciML function whose initialization data is being reconstructed.
- `u0`, `p`: Values supplied to `remake`; either may be `missing` when not overridden.
- `t0`: The new initial independent-variable value.
- `newu0`, `newp`: Concrete state and parameter values already resolved by `remake`.
- `ctx`: A [`RemakeInitializationDataContext`](@ref).

# Returns

- Reconstructed initialization data, or `nothing` when `scimlfn` has none. The generic
  method preserves the existing initialization callbacks and maps.

# Extension Rules

Symbolic-system packages may specialize on `sys` and function types they own. A method
must accept the context argument, must handle `missing` user overrides, and must return
data accepted by the target SciML function constructor. It must not mutate `u0`, `p`,
`newu0`, or `newp` unless those objects' public contracts explicitly permit mutation.

# Example

```julia
struct MyInitializationSystem end

function SciMLBase.remake_initialization_data(
        ::MyInitializationSystem, scimlfn, u0, t0, p, newu0, newp, ctx
    )
    return (; previous = scimlfn.initialization_data, newu0, newp)
end
```
"""
function remake_initialization_data(sys, scimlfn, u0, t0, p, newu0, newp, ctx::RemakeInitializationDataContext = RemakeInitializationDataContext())
    if !has_initialization_data(scimlfn)
        return nothing
    end
    initdata = scimlfn.initialization_data
    return reconstruct_initialization_data(
        nothing, initdata.initializeprob, initdata.update_initializeprob!,
        initdata.initializeprobmap, initdata.initializeprobpmap;
        is_update_oop = initdata isa OverrideInitData ? initdata.is_update_oop : Val(false),
        initializeprob_du0map = initdata isa OverrideInitData ? initdata.initializeprob_du0map : nothing
    )
end

"""
    remake(
        prob::BVProblem; f = missing, u0 = missing, tspan = missing,
        p = missing, kwargs = missing, problem_type = missing, _kwargs...
    )

Remake the given `BVProblem`.
"""
function remake(
        prob::BVProblem{uType, tType, iip, nlls}; f = missing, bc = missing,
        u0 = missing, tspan = missing, p = missing, kwargs = missing, problem_type = missing,
        interpret_symbolicmap = true, use_defaults = false, _kwargs...
    ) where {
        uType, tType, iip, nlls,
    }
    if tspan === missing
        tspan = prob.tspan
    end

    u0, p = updated_u0_p(prob, u0, p, tspan[1]; interpret_symbolicmap, use_defaults)

    if problem_type === missing
        problem_type = prob.problem_type
    end

    twopoint = problem_type isa TwoPointBVProblem

    if bc === missing
        bc = prob.f.bc
    end

    if f === missing
        _f = prob.f
    elseif f isa BVPFunction
        _f = f
        bc = f.bc
    elseif specialization(prob.f) === FunctionWrapperSpecialize
        ptspan = promote_tspan(tspan)
        if iip
            _f = BVPFunction{iip, FunctionWrapperSpecialize, twopoint}(
                wrapfun_iip(
                    f,
                    (u0, u0, p, ptspan[1])
                ), bc; prob.f.bcresid_prototype
            )
        else
            _f = BVPFunction{iip, FunctionWrapperSpecialize, twopoint}(
                wrapfun_oop(
                    f,
                    (u0, p, ptspan[1])
                ), bc; prob.f.bcresid_prototype
            )
        end
    else
        _f = BVPFunction{isinplace(prob), specialization(prob.f), twopoint}(
            f, bc;
            prob.f.bcresid_prototype
        )
    end

    return if kwargs === missing
        # Splat as NamedTuples to stay off the `merge(::Any, ::Pairs)` invalidation path.
        BVProblem{iip}(
            _f, bc, u0, tspan, p; problem_type, nlls = Val(nlls),
            (values(prob.kwargs)::NamedTuple)..., (values(_kwargs)::NamedTuple)...
        )
    else
        BVProblem{iip}(_f, bc, u0, tspan, p; problem_type, nlls = Val(nlls), kwargs...)
    end
end

"""
    remake(
        prob::SDEProblem; f = missing, g = missing, u0 = missing, tspan = missing,
        p = missing, noise = missing, noise_rate_prototype = missing,
        seed = missing, kwargs = missing, _kwargs...
    )

Remake the given `SDEProblem`.
"""
function remake(
        prob::SDEProblem;
        f = missing,
        g = missing,
        u0 = missing,
        tspan = missing,
        p = missing,
        noise = missing,
        noise_rate_prototype = missing,
        interpret_symbolicmap = true,
        use_defaults = false,
        seed = missing,
        kwargs = missing,
        lazy_initialization = nothing,
        build_initializeprob = Val{true},
        _kwargs...
    )
    if tspan === missing
        tspan = prob.tspan
    end

    newu0, newp = updated_u0_p(prob, u0, p, tspan[1]; interpret_symbolicmap, use_defaults)

    if build_initializeprob == Val{true} || build_initializeprob == true
        if f !== missing && has_initialization_data(f)
            initialization_data = remake_initialization_data(
                prob.f.sys, f, u0, tspan[1], p, newu0, newp
            )
        else
            initialization_data = remake_initialization_data(
                prob.f.sys, prob.f, u0, tspan[1], p, newu0, newp
            )
        end
    else
        initialization_data = nothing
    end

    if noise === missing
        noise = prob.noise
    end

    if noise_rate_prototype === missing
        noise_rate_prototype = prob.noise_rate_prototype
    end

    if seed === missing
        seed = prob.seed
    end
    f = coalesce(f, prob.f)
    g = coalesce(g, prob.g)
    f = remake(prob.f; f, g, initialization_data)
    iip = isinplace(prob)

    prob = if kwargs === missing
        # Splat as NamedTuples to stay off the `merge(::Any, ::Pairs)` invalidation path.
        SDEProblem{iip}(
            f,
            newu0,
            tspan,
            newp;
            noise,
            noise_rate_prototype,
            seed,
            (values(prob.kwargs)::NamedTuple)...,
            (values(_kwargs)::NamedTuple)...
        )
    else
        SDEProblem{iip}(f, newu0, tspan, newp; noise, noise_rate_prototype, seed, kwargs...)
    end

    u0, p = maybe_eager_initialize_problem(prob, initialization_data, lazy_initialization)
    @reset prob.u0 = u0
    @reset prob.p = p

    return prob
end

function remake(
        prob::DDEProblem; f = missing, h = missing, u0 = missing,
        tspan = missing, p = missing, constant_lags = missing,
        dependent_lags = missing, order_discontinuity_t0 = missing,
        neutral = missing, kwargs = missing, interpret_symbolicmap = true,
        use_defaults = false, lazy_initialization = nothing, build_initializeprob = Val{true},
        _kwargs...
    )
    if tspan === missing
        tspan = prob.tspan
    end

    newu0, newp = updated_u0_p(prob, u0, p, tspan[1]; interpret_symbolicmap, use_defaults)

    if build_initializeprob == Val{true} || build_initializeprob == true
        if f !== missing && has_initialization_data(f)
            initialization_data = remake_initialization_data(
                prob.f.sys, f, u0, tspan[1], p, newu0, newp
            )
        else
            initialization_data = remake_initialization_data(
                prob.f.sys, prob.f, u0, tspan[1], p, newu0, newp
            )
        end
    else
        initialization_data = nothing
    end

    f = coalesce(f, prob.f)
    f = remake(prob.f; f, initialization_data)

    h = coalesce(h, prob.h)
    constant_lags = coalesce(constant_lags, prob.constant_lags)
    dependent_lags = coalesce(dependent_lags, prob.dependent_lags)
    order_discontinuity_t0 = coalesce(order_discontinuity_t0, prob.order_discontinuity_t0)
    neutral = coalesce(neutral, prob.neutral)

    iip = isinplace(prob)

    prob = if kwargs === missing
        # Splat as NamedTuples to stay off the `merge(::Any, ::Pairs)` invalidation path.
        DDEProblem{iip}(
            f,
            newu0,
            h,
            tspan,
            newp;
            constant_lags,
            dependent_lags,
            order_discontinuity_t0,
            neutral,
            (values(prob.kwargs)::NamedTuple)...,
            (values(_kwargs)::NamedTuple)...
        )
    else
        DDEProblem{iip}(
            f, newu0, h, tspan, newp; constant_lags, dependent_lags,
            order_discontinuity_t0, neutral, kwargs...
        )
    end

    u0, p = maybe_eager_initialize_problem(prob, initialization_data, lazy_initialization)
    @reset prob.u0 = u0
    @reset prob.p = p

    return prob
end

function remake(
        prob::SDDEProblem;
        f = missing,
        g = missing,
        h = missing,
        u0 = missing,
        tspan = missing,
        p = missing,
        constant_lags = missing,
        dependent_lags = missing,
        order_discontinuity_t0 = missing,
        neutral = missing,
        noise = missing,
        noise_rate_prototype = missing,
        interpret_symbolicmap = true,
        use_defaults = false,
        seed = missing,
        kwargs = missing,
        lazy_initialization = nothing,
        build_initializeprob = Val{true},
        _kwargs...
    )
    if tspan === missing
        tspan = prob.tspan
    end

    newu0, newp = updated_u0_p(prob, u0, p, tspan[1]; interpret_symbolicmap, use_defaults)

    if build_initializeprob == Val{true} || build_initializeprob == true
        if f !== missing && has_initialization_data(f)
            initialization_data = remake_initialization_data(
                prob.f.sys, f, u0, tspan[1], p, newu0, newp
            )
        else
            initialization_data = remake_initialization_data(
                prob.f.sys, prob.f, u0, tspan[1], p, newu0, newp
            )
        end
    else
        initialization_data = nothing
    end

    if noise === missing
        noise = prob.noise
    end

    if noise_rate_prototype === missing
        noise_rate_prototype = prob.noise_rate_prototype
    end

    if seed === missing
        seed = prob.seed
    end

    f = coalesce(f, prob.f)
    g = coalesce(g, prob.g)
    f = remake(prob.f; f, g, initialization_data)
    iip = isinplace(prob)

    h = coalesce(h, prob.h)
    constant_lags = coalesce(constant_lags, prob.constant_lags)
    dependent_lags = coalesce(dependent_lags, prob.dependent_lags)
    order_discontinuity_t0 = coalesce(order_discontinuity_t0, prob.order_discontinuity_t0)
    neutral = coalesce(neutral, prob.neutral)

    prob = if kwargs === missing
        # Splat as NamedTuples to stay off the `merge(::Any, ::Pairs)` invalidation path.
        SDDEProblem{iip}(
            f,
            g,
            newu0,
            h,
            tspan,
            newp;
            noise,
            noise_rate_prototype,
            seed,
            constant_lags,
            dependent_lags,
            order_discontinuity_t0,
            neutral,
            (values(prob.kwargs)::NamedTuple)...,
            (values(_kwargs)::NamedTuple)...
        )
    else
        SDDEProblem{iip}(
            f, g, newu0, tspan, newp; noise, noise_rate_prototype, seed, constant_lags,
            dependent_lags, order_discontinuity_t0, neutral, kwargs...
        )
    end

    u0, p = maybe_eager_initialize_problem(prob, initialization_data, lazy_initialization)
    @reset prob.u0 = u0
    @reset prob.p = p

    return prob
end

"""
    remake(
        prob::DAEProblem; f = missing, du0 = missing, u0 = missing, tspan = missing,
        p = missing, differential_vars = missing, kwargs = missing, _kwargs...
    )

Remake the given `DAEProblem`.
If `u0` or `p` are given as symbolic maps `ModelingToolkit.jl` has to be loaded.
"""
function remake(
        prob::DAEProblem; f = missing,
        du0 = missing,
        u0 = missing,
        tspan = missing,
        p = missing,
        differential_vars = missing,
        kwargs = missing,
        interpret_symbolicmap = true,
        use_defaults = false,
        lazy_initialization = nothing,
        build_initializeprob = Val{true},
        _kwargs...
    )
    if tspan === missing
        tspan = prob.tspan
    end

    newu0, newp = updated_u0_p(prob, u0, p, tspan[1]; interpret_symbolicmap, use_defaults)

    if build_initializeprob == Val{true} || build_initializeprob == true
        if f !== missing && has_initialization_data(f)
            initialization_data = remake_initialization_data(
                prob.f.sys, f, u0, tspan[1], p, newu0, newp
            )
        else
            initialization_data = remake_initialization_data(
                prob.f.sys, prob.f, u0, tspan[1], p, newu0, newp
            )
        end
    else
        initialization_data = nothing
    end

    f = coalesce(f, prob.f)
    f = remake(prob.f; f, initialization_data)

    du0 = coalesce(du0, prob.du0)
    differential_vars = coalesce(differential_vars, prob.differential_vars)

    iip = isinplace(prob)

    prob = if kwargs === missing
        # Splat as NamedTuples to stay off the `merge(::Any, ::Pairs)` invalidation path.
        DAEProblem{iip}(f, du0, newu0, tspan, newp, prob.problem_type; differential_vars, (values(prob.kwargs)::NamedTuple)..., (values(_kwargs)::NamedTuple)...)
    else
        DAEProblem{iip}(f, du0, newu0, tspan, newp, prob.problem_type; differential_vars, kwargs...)
    end

    u0, p = maybe_eager_initialize_problem(prob, initialization_data, lazy_initialization)
    @reset prob.u0 = u0
    @reset prob.p = p

    return prob
end

"""
    remake(
        prob::OptimizationProblem; f = missing, u0 = missing, p = missing,
        lb = missing, ub = missing, int = missing, lcons = missing, ucons = missing,
        sense = missing, problem_type = missing, kwargs = missing, _kwargs...
    )

Remake the given `OptimizationProblem`.
If `u0` or `p` are given as symbolic maps `ModelingToolkit.jl` has to be loaded.
"""
function remake(
        prob::OptimizationProblem;
        f = missing,
        u0 = missing,
        p = missing,
        lb = missing,
        ub = missing,
        int = missing,
        lcons = missing,
        ucons = missing,
        sense = missing,
        problem_type = missing,
        kwargs = missing,
        interpret_symbolicmap = true,
        use_defaults = false,
        _kwargs...
    )
    u0, p = updated_u0_p(prob, u0, p; interpret_symbolicmap, use_defaults)
    if f === missing
        f = prob.f
    end
    if problem_type === missing
        problem_type = prob.problem_type
    end
    if lb === missing
        lb = prob.lb
    end
    if ub === missing
        ub = prob.ub
    end
    if int === missing
        int = prob.int
    end
    if lcons === missing
        lcons = prob.lcons
    end
    if ucons === missing
        ucons = prob.ucons
    end
    if sense === missing
        sense = prob.sense
    end

    return if kwargs === missing
        # Splat as NamedTuples to stay off the `merge(::Any, ::Pairs)` invalidation path.
        OptimizationProblem{isinplace(prob)}(;
            f, u0, p, lb,
            ub, int,
            lcons, ucons,
            sense, problem_type, (values(prob.kwargs)::NamedTuple)...,
            (values(_kwargs)::NamedTuple)...
        )
    else
        OptimizationProblem{isinplace(prob)}(;
            f, u0, p, lb,
            ub, int,
            lcons, ucons, problem_type,
            sense, kwargs...
        )
    end
end

"""
    remake(
        prob::NonlinearProblem; f = missing, u0 = missing, p = missing,
        problem_type = missing, kwargs = missing, _kwargs...
    )

Remake the given `NonlinearProblem`.
If `u0` or `p` are given as symbolic maps `ModelingToolkit.jl` has to be loaded.
"""
function remake(
        prob::NonlinearProblem;
        f = missing,
        u0 = missing,
        p = missing,
        problem_type = missing,
        lb = missing,
        ub = missing,
        kwargs = missing,
        interpret_symbolicmap = true,
        use_defaults = false,
        lazy_initialization = nothing,
        build_initializeprob = Val{true},
        _kwargs...
    )
    newu0, newp = updated_u0_p(prob, u0, p; interpret_symbolicmap, use_defaults)

    if build_initializeprob == Val{true} || build_initializeprob == true
        if f !== missing && has_initialization_data(f)
            initialization_data = remake_initialization_data(
                prob.f.sys, f, u0, nothing, p, newu0, newp
            )
        else
            initialization_data = remake_initialization_data(
                prob.f.sys, prob.f, u0, nothing, p, newu0, newp
            )
        end
    else
        initialization_data = nothing
    end

    f = coalesce(f, prob.f)
    f = remake(prob.f; f, initialization_data)

    if problem_type === missing
        problem_type = prob.problem_type
    end
    if lb === missing
        lb = prob.lb
    end
    if ub === missing
        ub = prob.ub
    end

    prob = if kwargs === missing
        # Splat as NamedTuples (not the `Pairs` directly) to keep the lowered
        # kwarg merges off the invalidation-prone `merge(::Any, ::Pairs)` path.
        NonlinearProblem{isinplace(prob)}(;
            f, u0 = newu0, p = newp,
            problem_type, lb, ub,
            (values(prob.kwargs)::NamedTuple)..., (values(_kwargs)::NamedTuple)...
        )
    else
        NonlinearProblem{isinplace(prob)}(;
            f, u0 = newu0, p = newp,
            problem_type, lb, ub, kwargs...
        )
    end

    u0, p = maybe_eager_initialize_problem(prob, initialization_data, lazy_initialization)
    @reset prob.u0 = u0
    @reset prob.p = p

    return prob
end

function remake(
        prob::SteadyStateProblem;
        f = missing,
        u0 = missing,
        p = missing,
        lowered_problem = missing,
        kwargs = missing,
        interpret_symbolicmap = true,
        use_defaults = false,
        lazy_initialization = nothing,
        build_initializeprob = Val{true},
        _kwargs...
    )
    newu0, newp = updated_u0_p(prob, u0, p; interpret_symbolicmap, use_defaults)

    if build_initializeprob == Val{true} || build_initializeprob == true
        if f !== missing && has_initialization_data(f)
            initialization_data = remake_initialization_data(
                prob.f.sys, f, u0, Inf, p, newu0, newp
            )
        else
            initialization_data = remake_initialization_data(
                prob.f.sys, prob.f, u0, Inf, p, newu0, newp
            )
        end
    else
        initialization_data = nothing
    end

    f = coalesce(f, prob.f)
    f = remake(prob.f; f, initialization_data)

    if lowered_problem === missing
        lowered_problem = prob.lowered_problem
    end

    prob = if kwargs === missing
        # Splat as NamedTuples to stay off the `merge(::Any, ::Pairs)` invalidation path.
        SteadyStateProblem{isinplace(prob)}(;
            f, u0 = newu0, p = newp, lowered_problem,
            (values(prob.kwargs)::NamedTuple)..., (values(_kwargs)::NamedTuple)...
        )
    else
        SteadyStateProblem{isinplace(prob)}(;
            f, u0 = newu0, p = newp, lowered_problem, kwargs...
        )
    end

    u0, p = maybe_eager_initialize_problem(prob, initialization_data, lazy_initialization)
    @reset prob.u0 = u0
    @reset prob.p = p

    return prob
end

"""
    remake(
        prob::NonlinearLeastSquaresProblem; f = missing, u0 = missing, p = missing,
        kwargs = missing, _kwargs...
    )

Remake the given `NonlinearLeastSquaresProblem`.
"""
function remake(
        prob::NonlinearLeastSquaresProblem; f = missing, u0 = missing, p = missing,
        lb = missing, ub = missing,
        interpret_symbolicmap = true, use_defaults = false, kwargs = missing,
        lazy_initialization = nothing, build_initializeprob = Val{true}, _kwargs...
    )
    newu0, newp = updated_u0_p(prob, u0, p; interpret_symbolicmap, use_defaults)

    if build_initializeprob == Val{true} || build_initializeprob == true
        if f !== missing && has_initialization_data(f)
            initialization_data = remake_initialization_data(
                prob.f.sys, f, u0, nothing, p, newu0, newp
            )
        else
            initialization_data = remake_initialization_data(
                prob.f.sys, prob.f, u0, nothing, p, newu0, newp
            )
        end
    else
        initialization_data = nothing
    end

    f = coalesce(f, prob.f)
    f = remake(prob.f; f, initialization_data)

    if lb === missing
        lb = prob.lb
    end
    if ub === missing
        ub = prob.ub
    end

    prob = if kwargs === missing
        # Splat as NamedTuples (not the `Pairs` directly) to keep the lowered
        # kwarg merges off the invalidation-prone `merge(::Any, ::Pairs)` path.
        prob = NonlinearLeastSquaresProblem{isinplace(prob)}(;
            f, u0 = newu0, p = newp, lb, ub,
            (values(prob.kwargs)::NamedTuple)..., (values(_kwargs)::NamedTuple)...
        )
    else
        prob = NonlinearLeastSquaresProblem{isinplace(prob)}(;
            f, u0 = newu0, p = newp, lb, ub, kwargs...
        )
    end

    u0, p = maybe_eager_initialize_problem(prob, initialization_data, lazy_initialization)
    @reset prob.u0 = u0
    @reset prob.p = p

    return prob
end

_scc_state_slice(newu0, offset, ::Val{N}) where {N} = newu0[(offset + 1):(offset + N)]

function _scc_state_slice(newu0::SVector, offset, ::Val{N}) where {N}
    values = ntuple(i -> newu0[offset + i], Val(N))
    return SVector{N, eltype(newu0)}(values)
end

function scc_update_subproblems(probs::Vector, newu0, newp, parameters_alias)
    offset = Ref(0)
    out = map(probs) do subprob
        u0 = state_values(subprob)
        if u0 === nothing
            return parameters_alias === Val(true) ? remake(subprob; p = newp) : subprob
        end
        # N should be inferred if `prob` and `subprob.u0` are type-stable.
        N = length(u0)
        _u0 = _scc_state_slice(newu0, offset[], Val(N))
        subprob = if parameters_alias === Val(true)
            remake(subprob; u0 = _u0, p = newp)
        else
            remake(subprob; u0 = _u0)
        end
        offset[] += length(state_values(subprob))
        return subprob
    end
    # Keep the caller's container eltype so homogeneous and heterogeneous
    # block vectors remake to one `SCCNonlinearProblem` type.
    if all(Base.Fix2(isa, eltype(probs)), out)
        out = copyto!(similar(probs), out)
    end
    return out
end

@inline _scc_update_subproblems(newu0, newp, ::Val{P}, offset::Int) where {P} = ()
@inline function _scc_update_subproblems(
        newu0, newp, ::Val{parameters_alias}, offset::Int,
        subprob, probs...
    ) where {parameters_alias}
    u0 = state_values(subprob)
    if u0 !== nothing
        N = length(state_values(subprob))
        _u0 = _scc_state_slice(newu0, offset, Val(N))
        if parameters_alias
            subprob = remake(subprob; u0 = _u0, p = newp)
        else
            subprob = remake(subprob; u0 = _u0)
        end
        offset += N
    end

    return (
        subprob,
        _scc_update_subproblems(newu0, newp, Val{parameters_alias}(), offset, probs...)...,
    )
end

function scc_update_subproblems(probs::Tuple, newu0, newp, ::Val{P}) where {P}
    return _scc_update_subproblems(newu0, newp, Val{P}(), 0, probs...)
end

"""
    remake(
        prob::SCCNonlinearProblem; u0 = missing, p = missing, probs = missing,
        parameters_alias = prob.parameters_alias, sys = missing, explicitfuns! = missing
    )

Remake the given `SCCNonlinearProblem`. `u0` is the state vector for the entire problem,
which will be chunked appropriately and used to `remake` the individual subproblems. `p`
is the parameter object for `prob`. If `parameters_alias`, the same parameter object will be
used to `remake` the individual subproblems. Otherwise if `p !== missing`, this function will
error and require that `probs` be specified. `probs` is the collection of subproblems. Even if
`probs` is explicitly specified, the value of `u0` provided to `remake` will be used to
override the values in `probs`. Subproblems without an initial guess consume no entries of
`u0`. If `parameters_alias`, they are remade with the new parameter object when `probs` is a
`Vector` and returned unchanged when it is a `Tuple`. `sys` is the index provider for the full
system.
"""
function remake(
        prob::SCCNonlinearProblem; u0 = missing, p = missing, probs = missing,
        parameters_alias = prob.parameters_alias, f = missing, sys = missing,
        interpret_symbolicmap = true, use_defaults = false, explicitfuns! = missing
    )
    if parameters_alias isa Bool
        parameters_alias = Val(parameters_alias)
    end
    if p !== missing && parameters_alias === Val(false) && probs === missing
        throw(ArgumentError("`parameters_alias` is `false` for the given `SCCNonlinearProblem`. Please provide the subproblems using the keyword `probs` with the parameters updated appropriately in each."))
    end
    newu0, newp = updated_u0_p(prob, u0, p; interpret_symbolicmap, use_defaults)
    if probs === missing
        probs = prob.probs
    end
    if explicitfuns! === missing
        explicitfuns! = prob.explictfuns!
    end
    if sys === missing
        sys = prob.f.sys
    end
    if u0 !== missing || p !== missing && parameters_alias === Val(true)
        probs = scc_update_subproblems(probs, newu0, newp, parameters_alias)
    end
    f = coalesce(f, prob.f)
    f = remake(f; sys)

    return SCCNonlinearProblem{
        typeof(probs), typeof(explicitfuns!), typeof(f), typeof(newp),
    }(
        probs, explicitfuns!, f, newp, parameters_alias
    )
end

function remake(
        prob::LinearProblem; u0 = missing, p = missing, A = missing, b = missing,
        f = missing, interpret_symbolicmap = true, use_defaults = false, kwargs = missing,
        _kwargs...
    )
    u0, p = updated_u0_p(prob, u0, p; interpret_symbolicmap, use_defaults)
    f = coalesce(f, prob.f)
    # We want to copy to avoid aliasing, but don't want to unnecessarily copy
    A = @coalesce(A, copy(prob.A))
    b = @coalesce(b, copy(prob.b))

    A, b = _get_new_A_b(f, p, A, b)

    if kwargs === missing
        # Splat as NamedTuples to stay off the `merge(::Any, ::Pairs)` invalidation path.
        return LinearProblem{isinplace(prob)}(A, b, p; u0, f, (values(prob.kwargs)::NamedTuple)..., (values(_kwargs)::NamedTuple)...)
    else
        return LinearProblem{isinplace(prob)}(A, b, p; u0, f, kwargs...)
    end
end

"""
    $(TYPEDSIGNATURES)

A helper function to call `get_new_A_b` if `f isa SymbolicLinearInterface`.
"""
_get_new_A_b(f, p, A, b; kw...) = A, b

function _get_new_A_b(f::SymbolicLinearInterface, p, A, b; kw...)
    return get_new_A_b(f.sys, f, p, A, b; kw...)
end

"""
    get_new_A_b(root_indp, f, p, A, b; kwargs...) -> (new_A, new_b)

Return the matrix and right-hand side for a symbolic `LinearProblem` after `remake`.

# Arguments

- `root_indp`: The innermost index provider obtained by recursively following
  `SymbolicIndexingInterface.symbolic_container`; this is the primary extension dispatch
  argument.
- `f`: The problem's [`SymbolicLinearInterface`](@ref).
- `p`: The remade parameter object.
- `A`, `b`: Copies of the previous matrix and right-hand side.

# Keywords

Implementations must accept and forward arbitrary keyword arguments for compatibility
with future symbolic remake options.

# Returns

- `(new_A, new_b)`: Updated linear-system data. Implementations may mutate and return
  `A` and `b`, or return replacement objects.

# Extension Rules

Symbolic-system packages may specialize on `root_indp` and interface types they own. The
returned objects must define the same linear problem represented by `f` and `p`, and must
remain valid inputs to the original `LinearProblem` constructor.

# Example

```julia
struct MyLinearSystem end

function SciMLBase.get_new_A_b(::MyLinearSystem, f, p, A, b; kwargs...)
    f.update_Ab(A, b, p)
    return A, b
end
```
"""
get_new_A_b(root_indp, f, p, A, b; kw...) = A, b

function varmap_has_var(varmap, var)
    return haskey(varmap, var) || hasname(var) && haskey(varmap, getname(var))
end

function varmap_get(varmap, var, default = nothing)
    if haskey(varmap, var)
        return varmap[var]
    end
    if hasname(var)
        name = getname(var)
        if haskey(varmap, name)
            return varmap[name]
        end
    end
    return default
end

"""
    detect_cycles(indp, varmap, syms) -> Bool

Return whether symbolic substitutions in `varmap` contain a cycle involving `syms`.

# Arguments

- `indp`: An index provider used for extension dispatch.
- `varmap`: A symbolic assignment map.
- `syms`: Symbols whose dependencies should be checked.

# Returns

- `Bool`: The result from the innermost symbolic container. The generic fallback returns
  `false` when no more specific container method exists.

# Extension Rules

Symbolic-system packages may specialize this function for index-provider types they own.
A method must return `true` only for a dependency cycle that prevents deterministic
symbolic replacement; it must not mutate `varmap` or `syms`.

# Example

```julia
struct MyCycleCheckedSystem end
SciMLBase.detect_cycles(::MyCycleCheckedSystem, varmap, syms) =
    any(sym -> get(varmap, sym, nothing) === sym, syms)
```
"""
function detect_cycles(indp, varmap, syms)
    if hasmethod(symbolic_container, Tuple{typeof(indp)}) &&
            (sc = symbolic_container(indp)) != indp
        return detect_cycles(sc, varmap, syms)
    else
        return false
    end
end

anydict(d::Dict{Any, Any}) = d
anydict(d) = Dict{Any, Any}(d)
anydict() = Dict{Any, Any}()

function _updated_u0_p_internal(
        prob, ::Missing, ::Missing, t0; interpret_symbolicmap = true, use_defaults = false
    )
    return state_values(prob), parameter_values(prob)
end
function _updated_u0_p_internal(
        prob, ::Missing, p, t0; interpret_symbolicmap = true, use_defaults = false
    )
    u0 = state_values(prob)

    if p isa AbstractArray && isempty(p)
        return _updated_u0_p_internal(
            prob, u0, parameter_values(prob), t0; interpret_symbolicmap
        )
    end
    eltype(p) <: Pair && interpret_symbolicmap || return u0, p
    defs = default_values(prob)
    p = fill_p(prob, anydict(p); defs, use_defaults)
    return _updated_u0_p_symmap(prob, u0, Val(false), p, Val(true), t0)
end

function _updated_u0_p_internal(
        prob, u0, ::Missing, t0; interpret_symbolicmap = true, use_defaults = false
    )
    p = parameter_values(prob)

    eltype(u0) <: Pair || return u0, p
    defs = default_values(prob)
    u0 = fill_u0(prob, anydict(u0); defs, use_defaults)
    return _updated_u0_p_symmap(prob, u0, Val(true), p, Val(false), t0)
end

function _updated_u0_p_internal(
        prob, u0, p, t0; interpret_symbolicmap = true, use_defaults = false
    )
    isu0symbolic = eltype(u0) <: Pair
    ispsymbolic = eltype(p) <: Pair && interpret_symbolicmap

    if !isu0symbolic && !ispsymbolic
        return u0, p
    end
    defs = default_values(prob)
    if isu0symbolic
        u0 = fill_u0(prob, anydict(u0); defs, use_defaults)
    end
    if ispsymbolic
        p = fill_p(prob, anydict(p); defs, use_defaults)
    end
    return _updated_u0_p_symmap(prob, u0, Val(isu0symbolic), p, Val(ispsymbolic), t0)
end

function fill_u0(prob, u0; defs = nothing, use_defaults = false)
    return fill_vars(
        prob, u0; defs, use_defaults, allsyms = variable_symbols(prob),
        index_function = variable_index, value_function = state_values
    )
end

function fill_p(prob, p; defs = nothing, use_defaults = false)
    return fill_vars(
        prob, p; defs, use_defaults, allsyms = parameter_symbols(prob),
        index_function = parameter_index, value_function = parameter_values
    )
end

is_symbolic_value(val) = symbolic_type(val) !== NotSymbolic()

# Append the elements of the array symbol `sym` to `scalar_syms`, and return `defs` with the
# default of `sym` given to the elements that have none.
function scalarize_symbol!(scalar_syms, defs, sym)
    elements = collect(sym)
    append!(scalar_syms, elements)
    defs === nothing && return defs
    defval = varmap_get(defs, sym)
    defval === nothing && return defs
    defs = Dict{Any, Any}(defs)
    for (element, value) in zip(elements, defval)
        get!(defs, element, value)
    end
    return defs
end

function fill_vars(
        prob, varmap; defs = nothing, use_defaults = false, allsyms, index_function,
        value_function
    )
    scalar_syms = Any[]
    for sym in allsyms
        if symbolic_type(sym) == ArraySymbolic() &&
                index_function(prob, sym) isa AbstractArray
            defs = scalarize_symbol!(scalar_syms, defs, sym)
        else
            push!(scalar_syms, sym)
        end
    end
    allsyms = scalar_syms
    idx_to_vsym = anydict(index_function(prob, sym) => sym for sym in allsyms)
    entries = Tuple{Any, Any, Any}[]
    unknown_idxs = Set{Any}()
    for (k, v) in varmap
        v === nothing && continue
        idx = index_function(prob, k)
        idx === nothing && continue
        push!(entries, (k, v, idx))
        idx isa AbstractArray || haskey(idx_to_vsym, idx) || push!(unknown_idxs, idx)
    end
    # An array symbol can have one index of the provider's own type instead of an array of
    # indices. If `varmap` sets an element of such an array, split it into its elements.
    split_idxs = anydict()
    split_arrays = Set{Any}()
    # the indices of the elements of the array symbols that have their own entry below
    array_idxs = anydict()
    if !isempty(unknown_idxs)
        scalar_syms = Any[]
        for sym in allsyms
            if symbolic_type(sym) == ArraySymbolic()
                idxs = [index_function(prob, element) for element in collect(sym)]
                if any(in(unknown_idxs), idxs)
                    split_idxs[index_function(prob, sym)] = array_idxs[sym] = idxs
                    push!(split_arrays, sym)
                    defs = scalarize_symbol!(scalar_syms, defs, sym)
                    continue
                end
            end
            push!(scalar_syms, sym)
        end
        allsyms = scalar_syms
        idx_to_vsym = anydict(index_function(prob, sym) => sym for sym in allsyms)
    end
    sym_to_idx = anydict()
    idx_to_sym = anydict()
    idx_to_val = anydict()
    element_idxs = Set{Any}()
    # Arrays go first, so that the value of an element replaces that of its array. The order
    # of the pairs is not available, since `varmap` is a `Dict`.
    for arrays in (true, false), (k, v, idx) in entries
        idx = get(split_idxs, idx, idx)
        (idx isa AbstractArray) == arrays || continue
        if arrays
            # The indices can have another shape than the array, for example `1:4` for a matrix.
            array_idxs[k] = v isa AbstractArray && length(v) == length(idx) ?
                reshape(idx, axes(v)) : idx
        else
            push!(element_idxs, idx)
        end
        # If `k` is an array symbolic, and `[:k => [1.0, 2.0]]` is provided
        if idx isa AbstractArray && symbolic_type(k) == ScalarSymbolic()
            k = [idx_to_vsym[i] for i in idx]
        elseif !(idx isa AbstractArray) || symbolic_type(k) != ArraySymbolic()
            idx = (idx,)
            k = (k,)
            v = (v,)
        else
            k = collect(k)
        end
        for (kk, vv, ii) in zip(k, v, idx)
            sym_to_idx[kk] = ii
            kk = idx_to_vsym[ii]
            sym_to_idx[kk] = ii
            idx_to_sym[ii] = kk
            idx_to_val[ii] = vv
        end
    end
    newvals = anydict()
    for (idx, val) in idx_to_val
        newvals[idx_to_sym[idx]] = val
    end
    # symbols may share an index, in which case the first one fills it
    aliased = length(idx_to_vsym) < length(allsyms)
    keep_val = aliased || !isempty(split_idxs)
    for sym in allsyms
        haskey(sym_to_idx, sym) && continue
        idx = index_function(prob, sym)
        haskey(idx_to_val, idx) && continue
        val = if defs !== nothing &&
                (defval = varmap_get(defs, sym)) !== nothing &&
                (symbolic_type(defval) != NotSymbolic() || use_defaults)
            defval
        elseif idx === nothing
            getsym(prob, sym)(prob)
        else
            value_function(prob, idx)
        end
        newvals[sym] = val
        keep_val && (idx_to_val[idx] = val)
    end
    for (k, v) in varmap
        haskey(sym_to_idx, k) && continue
        v === nothing && continue
        newvals[k] = v
    end
    # Expressions that reference the whole array see the element overrides.
    filter!(((_, idxs),) -> any(in(element_idxs), idxs), array_idxs)
    isempty(array_idxs) && return newvals, nothing
    arrays = anydict(k => [idx_to_val[idx] for idx in idxs] for (k, idxs) in array_idxs)
    foreach(k -> delete!(newvals, k), keys(arrays))
    if any(is_symbolic_value, values(newvals))
        dependencies = copy(newvals)
        for (k, idxs) in array_idxs
            dependencies[k] = map(Base.Fix1(getindex, idx_to_vsym), idxs)
        end
        if detect_cycles(prob, dependencies, allsyms)
            throw(CyclicDependencyError(dependencies, allsyms))
        end
    end
    # An array can depend on another one, so repeat until no further array is known.
    resolved = true
    while resolved
        resolved = false
        for (k, vals) in arrays
            haskey(newvals, k) && continue
            vals = [is_symbolic_value(v) ? symbolic_evaluate(v, newvals) : v for v in vals]
            arrays[k] = vals
            any(is_symbolic_value, vals) && continue
            newvals[k] = vals
            resolved = true
        end
    end
    # Expressions of the remaining arrays use the symbolic values of the elements.
    unresolved = filter(((k, _),) -> !haskey(newvals, k), arrays)
    if !isempty(unresolved)
        for (sym, val) in newvals
            is_symbolic_value(val) && (newvals[sym] = symbolic_evaluate(val, unresolved))
        end
    end
    for (k, idxs) in array_idxs
        array_idxs[k] = k in split_arrays ? map(Base.Fix1(getindex, idx_to_vsym), idxs) : nothing
    end
    return newvals, array_idxs
end

function remake_symbolic_buffer(prob, buffer, (varmap, arrays))
    arrays === nothing && return remake_buffer(prob, buffer, keys(varmap), values(varmap))

    # A whole-array slot may need to exist before the provider can write its elements.
    idxs = Any[]
    vals = Any[]
    for (k, elements) in arrays
        elements === nothing && continue
        push!(idxs, k)
        push!(vals, map(Base.Fix1(getindex, varmap), elements))
    end
    for (k, v) in varmap
        haskey(arrays, k) && continue
        push!(idxs, k)
        push!(vals, v)
    end
    return remake_buffer(prob, buffer, idxs, vals)
end

struct CyclicDependencyError <: Exception
    varmap::Dict{Any, Any}
    vars::Any
end

function Base.showerror(io::IO, err::CyclicDependencyError)
    println(io, "Detected cyclic dependency in initial values:")
    for (k, v) in err.varmap
        println(io, k, " => ", v)
    end
    return println(io, "While trying to solve for variables: ", err.vars)
end

function _updated_u0_p_symmap(prob, u0_map, ::Val{true}, p, ::Val{false}, t0)
    u0 = first(u0_map)
    isdep = any(symbolic_type(v) !== NotSymbolic() for (_, v) in u0)
    isdep || return remake_symbolic_buffer(prob, state_values(prob), u0_map), p

    if detect_cycles(prob, u0, variable_symbols(prob))
        throw(CyclicDependencyError(u0, variable_symbols(prob)))
    end
    for (k, v) in u0
        u0[k] = symbolic_type(v) === NotSymbolic() ? v : symbolic_evaluate(v, u0)
    end

    isdep = any(symbolic_type(v) !== NotSymbolic() for (_, v) in u0)
    isdep || return remake_symbolic_buffer(prob, state_values(prob), u0_map), p

    # FIXME: need to provide `u` since the observed function expects it.
    # This is sort of an implicit dependency on MTK. The values of `u` won't actually be
    # used, since any state symbols in the expression were substituted out earlier.
    temp_state = ProblemState(;
        u = state_values(prob), p, t = t0,
        h = is_markovian(prob) ? nothing : get_history_function(prob)
    )
    for (k, v) in u0
        u0[k] = symbolic_type(v) === NotSymbolic() ? v : getsym(prob, v)(temp_state)
    end
    return remake_symbolic_buffer(prob, state_values(prob), u0_map), p
end

function _updated_u0_p_symmap(prob, u0, ::Val{false}, p_map, ::Val{true}, t0)
    p = first(p_map)
    isdep = any(symbolic_type(v) !== NotSymbolic() for (_, v) in p)
    isdep || return u0, remake_symbolic_buffer(prob, parameter_values(prob), p_map)

    if detect_cycles(prob, p, parameter_symbols(prob))
        throw(CyclicDependencyError(p, parameter_symbols(prob)))
    end
    for (k, v) in p
        p[k] = symbolic_type(v) === NotSymbolic() ? v : symbolic_evaluate(v, p)
    end

    isdep = any(symbolic_type(v) !== NotSymbolic() for (_, v) in p)
    isdep || return u0, remake_symbolic_buffer(prob, parameter_values(prob), p_map)

    # FIXME: need to provide `p` since the observed function expects an `MTKParameters`
    # this is sort of an implicit dependency on MTK. The values of `p` won't actually be
    # used, since any parameter symbols in the expression were substituted out earlier.
    temp_state = ProblemState(;
        u = u0, p = parameter_values(prob), t = t0,
        h = is_markovian(prob) ? nothing : get_history_function(prob)
    )
    for (k, v) in p
        p[k] = symbolic_type(v) === NotSymbolic() ? v : getsym(prob, v)(temp_state)
    end
    return u0, remake_symbolic_buffer(prob, parameter_values(prob), p_map)
end

function _updated_u0_p_symmap(prob, u0_map, ::Val{true}, p_map, ::Val{true}, t0)
    u0 = first(u0_map)
    p = first(p_map)
    isu0dep = any(symbolic_type(v) !== NotSymbolic() for (_, v) in u0)
    ispdep = any(symbolic_type(v) !== NotSymbolic() for (_, v) in p)

    if !isu0dep && !ispdep
        return remake_symbolic_buffer(prob, state_values(prob), u0_map),
            remake_symbolic_buffer(prob, parameter_values(prob), p_map)
    end

    varmap = merge(u0, p)
    allsyms = [variable_symbols(prob); parameter_symbols(prob)]
    if detect_cycles(prob, varmap, allsyms)
        throw(CyclicDependencyError(varmap, allsyms))
    end
    if is_time_dependent(prob)
        varmap[only(independent_variable_symbols(prob))] = t0
    end
    for (k, v) in u0
        v = symbolic_type(v) === NotSymbolic() ? v : symbolic_evaluate(v, varmap)
        # if `symbolic_evaluate` can't get us a concrete value,
        # use the old one from `prob`.
        if symbolic_type(v) != NotSymbolic()
            v = getu(prob, k)(prob)
        end
        u0[k] = v
    end
    for (k, v) in p
        v = symbolic_type(v) === NotSymbolic() ? v : symbolic_evaluate(v, varmap)
        if symbolic_type(v) != NotSymbolic()
            v = getu(prob, k)(prob)
        end
        p[k] = v
    end
    return remake_symbolic_buffer(prob, state_values(prob), u0_map),
        remake_symbolic_buffer(prob, parameter_values(prob), p_map)
end

"""
    updated_u0_p(
        prob, u0, p, t0 = nothing; interpret_symbolicmap = true,
        use_defaults = false
    )

Resolve replacement initial conditions and parameters for a SciML problem.

Package authors implementing a `remake` method for a wrapper problem can use this to
preserve the symbolic-map and default-value behavior of [`remake`](@ref).
"""
function updated_u0_p(
        prob, u0, p, t0 = nothing; interpret_symbolicmap = true,
        use_defaults = false
    )
    if u0 === missing && p === missing
        return state_values(prob), parameter_values(prob)
    end
    if prob.f !== nothing && has_sys(prob.f) && prob.f.sys === nothing
        if interpret_symbolicmap && eltype(p) !== Union{} && eltype(p) <: Pair
            throw(
                ArgumentError(
                    "This problem does not support symbolic maps with " *
                        "`remake`, i.e. it does not have a symbolic origin. Please use `remake`" *
                        "with the `p` keyword argument as a vector of values (paying attention to" *
                        "parameter order) or pass `interpret_symbolicmap = false` as a keyword argument"
                )
            )
        end
        if eltype(u0) !== Union{} && eltype(u0) <: Pair
            throw(
                ArgumentError(
                    "This problem does not support symbolic maps with" *
                        " remake, i.e. it does not have a symbolic origin. Please use `remake`" *
                        "with the `u0` keyword argument as a vector of values, paying attention to the order."
                )
            )
        end
        return (u0 === missing ? state_values(prob) : u0),
            (p === missing ? parameter_values(prob) : p)
    end
    newu0,
        newp = _updated_u0_p_internal(
        prob, u0, p, t0; interpret_symbolicmap, use_defaults
    )
    return late_binding_update_u0_p(prob, u0, p, t0, newu0, newp)
end

"""
    LateBindingUpdateU0PContext()

Context passed to [`late_binding_update_u0_p`](@ref).

The context currently has no fields. It reserves a positional extension point for
symbolic-system packages. Extensions must accept it and must not assume that it remains
fieldless in later minor releases.
"""
struct LateBindingUpdateU0PContext end

"""
    late_binding_update_u0_p(prob, root_indp, u0, p, t0, newu0, newp, ctx) -> (u0, p)

Customize the state and parameter values produced by symbolic `remake`.

Symbolic-system packages may specialize this hook for their problem and root
index-provider types. `newu0` and `newp` have already been assembled from the
requested symbolic map; return their replacement pair after applying any
late-bound defaults or consistency rules. The generic method returns them
unchanged. `root_indp` is supplied for dispatch and is obtained by
[`get_root_indp`](@ref).

!!! warning "Developer API, not user API"
    This is a versioned symbolic-remake extension hook. Application code should
    call [`remake`](@ref), not this function.

# Example
```julia
function SciMLBase.late_binding_update_u0_p(
        prob::MyProblem, root::MySystem, u0, p, t0, newu0, newp, ctx
    )
    return fill_missing_defaults(root, newu0, newp)
end
```
"""
function late_binding_update_u0_p(prob, root_indp, u0, p, t0, newu0, newp, ctx::LateBindingUpdateU0PContext = LateBindingUpdateU0PContext())
    return newu0, newp
end

"""
    late_binding_update_u0_p(prob, u0, p, t0, newu0, newp, ctx) -> (u0, p)

Call the symbolic-remake extension hook after deriving the root index provider
with [`get_root_indp`](@ref). Solver code that does not already hold a root
provider should use this form.
"""
function late_binding_update_u0_p(prob, u0, p, t0, newu0, newp, ctx::LateBindingUpdateU0PContext = LateBindingUpdateU0PContext())
    root_indp = get_root_indp(prob)
    return late_binding_update_u0_p(prob, root_indp, u0, p, t0, newu0, newp, ctx)
end

# overloaded in MTK to intercept symbolic remake
function process_p_u0_symbolic(prob, p, u0)
    return if prob isa Union{AbstractDEProblem, OptimizationProblem, NonlinearProblem}
        throw(ArgumentError("Please load `ModelingToolkit.jl` in order to support symbolic remake."))
    else
        throw(ArgumentError("Symbolic remake for $(typeof(prob)) is currently not supported, consider opening an issue."))
    end
end

function maybe_eager_initialize_problem(
        prob::AbstractSciMLProblem, initialization_data,
        lazy_initialization::Union{Nothing, Bool}
    )
    if lazy_initialization === nothing
        lazy_initialization = !is_trivial_initialization(initialization_data)
    end
    if initialization_data !== nothing && !lazy_initialization &&
            (!is_time_dependent(prob) || current_time(prob) !== nothing)
        u0, p,
            _ = get_initial_values(
            prob, prob, prob.f, OverrideInit(), Val(isinplace(prob))
        )
        if u0 !== nothing && eltype(u0) == Any && isempty(u0)
            u0 = nothing
        end
    else
        u0 = state_values(prob)
        p = parameter_values(prob)
    end
    return u0, p
end

function remake(thing::AbstractJumpProblem; kwargs...)
    return parameterless_type(thing)(remake(thing.prob; kwargs...))
end

function remake(thing::AbstractEnsembleProblem; kwargs...)
    T = parameterless_type(thing)
    en_kwargs = [k for k in kwargs if first(k) ∈ fieldnames(T)]
    return T(remake(thing.prob; setdiff(kwargs, en_kwargs)...); en_kwargs...)
end
