# No Time Solution : Forward to `A.u`
Base.getindex(A::AbstractNoTimeSolution) = A.u[]
Base.getindex(A::AbstractNoTimeSolution, i::Int) = A.u[i]
Base.getindex(A::AbstractNoTimeSolution, I::Vararg{Int, N}) where {N} = A.u[I...]
Base.getindex(A::AbstractNoTimeSolution, I::AbstractArray{Int}) = A.u[I]
Base.getindex(A::AbstractNoTimeSolution, I::CartesianIndex) = A.u[I]
Base.getindex(A::AbstractNoTimeSolution, I::Colon) = A.u[I]
Base.getindex(A::AbstractTimeseriesSolution, I::AbstractArray{Int}) = solution_slice(A, I)
Base.setindex!(A::AbstractNoTimeSolution, v, i::Int) = (A.u[i] = v)
Base.setindex!(A::AbstractNoTimeSolution, v, I::Vararg{Int, N}) where {N} = (A.u[I] = v)
Base.size(A::AbstractNoTimeSolution) = size(A.u)
Base.:*(A::AbstractMatrix, sol::AbstractNoTimeSolution) = A * sol.u

# Disambiguators for `*(A, sol::AbstractNoTimeSolution)` against LinearAlgebra's
# structured-matrix and covector methods. Each forwards to `A * sol.u` so the
# specialized fast path in LinearAlgebra is preserved.
Base.:*(A::LinearAlgebra.Diagonal, sol::AbstractNoTimeSolution) = A * sol.u
Base.:*(A::LinearAlgebra.AbstractTriangular, sol::AbstractNoTimeSolution) = A * sol.u

# Covector A (Adjoint/Transpose of a vector) acting on a matrix-shape sol.
Base.:*(
    A::LinearAlgebra.Adjoint{<:Any, <:AbstractVector},
    sol::AbstractNoTimeSolution{<:Any, 2}
) = A * sol.u
Base.:*(
    A::LinearAlgebra.Transpose{<:Any, <:AbstractVector},
    sol::AbstractNoTimeSolution{<:Any, 2}
) = A * sol.u

# Covector A acting on a vector-shape sol (dot product). One Union method handles
# the general T case; tighter Number/Real variants disambiguate the LinearAlgebra
# specializations for those element types.
Base.:*(
    A::Union{
        LinearAlgebra.Adjoint{<:Any, <:AbstractVector},
        LinearAlgebra.Transpose{<:Any, <:AbstractVector},
    },
    sol::AbstractNoTimeSolution{<:Any, 1}
) = A * sol.u
Base.:*(
    A::LinearAlgebra.Adjoint{<:Number, <:AbstractVector},
    sol::AbstractNoTimeSolution{<:Number, 1}
) = A * sol.u
Base.:*(
    A::LinearAlgebra.Transpose{T, <:AbstractVector},
    sol::AbstractNoTimeSolution{T, 1}
) where {T <: Real} = A * sol.u

function Base.show(io::IO, m::MIME"text/plain", A::AbstractNoTimeSolution)
    if hasfield(typeof(A), :retcode)
        println(io, string("retcode: ", A.retcode))
    end
    print(io, "u: ")
    return show(io, m, A.u)
end

# For augmenting system information to enable symbol based indexing of interpolated solutions
function augment(
        A::DiffEqArray{T, N, Q, B}, sol::AbstractODESolution;
        discretes = nothing
    ) where {T, N, Q, B}
    p = hasproperty(sol.prob, :p) ? sol.prob.p : nothing
    return DiffEqArray(
        A.u, A.t, p, saved_symbol_provider(sol, true); discretes,
        sol.interp, sol.dense
    )
end

# SymbolicIndexingInterface.jl
const AbstractSolution = Union{AbstractTimeseriesSolution, AbstractNoTimeSolution}

Base.@propagate_inbounds function Base.getproperty(A::AbstractSolution, sym::Symbol)
    if sym === :ps
        return ParameterIndexingProxy(A)
    elseif sym === :u
        # Enzyme loses the shadow of `A` in `getfield(A, sym)` when `sym` is not a constant:
        # https://github.com/EnzymeAD/Enzyme.jl/issues/4266
        return getfield(A, :u)
    else
        return getfield(A, sym)
    end
end

SymbolicIndexingInterface.symbolic_container(A::AbstractSolution) = A.prob
SymbolicIndexingInterface.parameter_values(A::AbstractSolution) = parameter_values(A.prob)
function SymbolicIndexingInterface.parameter_values(A::AbstractSolution, i)
    return parameter_values(parameter_values(A), i)
end

SymbolicIndexingInterface.symbolic_container(A::AbstractPDESolution) = A.disc_data.pdesys

SymbolicIndexingInterface.is_independent_variable(::AbstractNoTimeSolution, sym) = false

SymbolicIndexingInterface.independent_variable_symbols(::AbstractNoTimeSolution) = []

SymbolicIndexingInterface.is_time_dependent(::AbstractTimeseriesSolution) = true

SymbolicIndexingInterface.is_time_dependent(::AbstractNoTimeSolution) = false

# TODO make this nontrivial once dynamic state selection works
SymbolicIndexingInterface.constant_structure(::AbstractSolution) = true
SymbolicIndexingInterface.state_values(A::AbstractNoTimeSolution) = A.u

function get_saved_subsystem(sol::T) where {T <: AbstractTimeseriesSolution}
    return hasfield(T, :saved_subsystem) ? sol.saved_subsystem : nothing
end

# SymbolicIndexingInterface reads reconstructed states from a solution, but
# interpolants and resampled DiffEqArrays hold only the saved columns. Keep
# numeric indexing in storage order and map just the symbolic state reads.
struct SavedSymbolProvider{S, M}
    sol::S
    positions::M
    compact::Bool
end
SymbolicIndexingInterface.symbolic_container(provider::SavedSymbolProvider) = provider.sol

function saved_symbol_provider(sol, compact)
    ss = get_saved_subsystem(sol)
    ss === nothing && return sol
    ss.state_map isa AbstractDict || return sol
    return SavedSymbolProvider(sol, ss.state_map, compact)
end

function saved_position(provider, i)
    pos = get(provider.positions, i, nothing)
    pos === nothing && throw(ArgumentError("State $i was not saved. Include it in save_idxs to query it."))
    return provider.compact ? pos : i
end

function SymbolicIndexingInterface.variable_index(provider::SavedSymbolProvider, sym)
    i = variable_index(provider.sol, sym)
    i === nothing && return nothing
    i isa AbstractArray && return map(Base.Fix1(saved_position, provider), i)
    return saved_position(provider, i)
end

"""
    saved_slot(u) -> Union{Int, Nothing}

Return the integer index into the originating solution's saved timeseries (`sol.t` / `sol.u`)
when `u` is a projected state view evaluated for a saved solution sample (such as `sol[obs]`,
`sol[obs, i]`, `sol[obs, ids]`, or `sol[obs, mask]` on a solution with a [`SavedSubsystem`](@ref)).

Return `nothing` when `u` does not correspond to a saved timeseries slot, including interpolated
queries (`sol(t; idxs = obs)` and `sol(ts; idxs = obs)`), non-projected state arrays, and
other state representations.

Stateful observed evaluators (such as `ModelingToolkit.jl` Model Exchange FMI replay) use
`saved_slot(u)` alongside `SymbolicIndexingInterface.symbolic_container(u)` to distinguish
saved samples that share the same physical state and time (for example across retained restarts).
"""
saved_slot(_) = nothing

# An observed function can depend on states that are not in its name.
# Check the actual reads and never substitute u0 for an omitted state.
struct SavedStateView{T, N, V, P, S, I <: Union{Nothing, Int}} <: AbstractArray{T, N}
    values::V
    provider::P
    sol::S
    dims::NTuple{N, Int}
    slot::I
end

Base.IndexStyle(::Type{<:SavedStateView}) = IndexLinear()
Base.size(u::SavedStateView) = u.dims
Base.getindex(u::SavedStateView, i::Int) = u.values[saved_position(u.provider, i)]
SymbolicIndexingInterface.symbolic_container(u::SavedStateView) = u.sol
saved_slot(u::SavedStateView) = u.slot

struct SavedSlotValue{V, S}
    values::V
    slot::Int
    sol::S
end

Base.@propagate_inbounds Base.getindex(u::SavedSlotValue, I...) = u.values[I...]
Base.size(u::SavedSlotValue) = size(u.values)
Base.axes(u::SavedSlotValue) = axes(u.values)
Base.length(u::SavedSlotValue) = length(u.values)
Base.ndims(u::SavedSlotValue) = ndims(u.values)
Base.eltype(::Type{SavedSlotValue{V, S}}) where {V, S} = eltype(V)
Base.eltype(u::SavedSlotValue) = eltype(u.values)
Base.firstindex(u::SavedSlotValue) = firstindex(u.values)
Base.lastindex(u::SavedSlotValue) = lastindex(u.values)
Base.eachindex(u::SavedSlotValue) = eachindex(u.values)
Base.iterate(u::SavedSlotValue, state...) = iterate(u.values, state...)
Base.@propagate_inbounds Base.view(u::SavedSlotValue, I...) = view(u.values, I...)

@inline _wrap_saved_slot(values, slot::Int, sol) = SavedSlotValue(values, slot, sol)
@inline _unwrap_saved_slot(u::SavedSlotValue) = u.values
@inline _unwrap_saved_slot(u) = u
@inline _saved_slot_index(u::SavedSlotValue) = u.slot
@inline _saved_slot_index(_) = nothing
@inline _saved_slot_sol(u::SavedSlotValue, _) = u.sol
@inline _saved_slot_sol(_, fallback) = fallback
@inline _to_slot_index(_, i::Integer) = Int(i)
@inline _to_slot_index(_, i::CartesianIndex{1}) = Int(only(Tuple(i)))
@inline _to_slot_index(u, i::CartesianIndex) = LinearIndices(u)[i]

struct SavedObservationProvider{S <: AbstractTimeseriesSolution}
    sol::S
end

SymbolicIndexingInterface.is_timeseries(::Type{SavedObservationProvider{S}}) where {S} =
    SymbolicIndexingInterface.is_timeseries(S)
SymbolicIndexingInterface.is_parameter_timeseries(::Type{SavedObservationProvider{S}}) where {S} =
    is_parameter_timeseries(S)
SymbolicIndexingInterface.symbolic_container(p::SavedObservationProvider) = p.sol
SymbolicIndexingInterface.parameter_values(p::SavedObservationProvider) = parameter_values(p.sol)
SymbolicIndexingInterface.parameter_values(p::SavedObservationProvider, i) =
    parameter_values(p.sol, i)
SymbolicIndexingInterface.current_time(p::SavedObservationProvider) = current_time(p.sol)
SymbolicIndexingInterface.current_time(p::SavedObservationProvider, i) = current_time(p.sol, i)
SymbolicIndexingInterface.current_time(p::SavedObservationProvider, ::Colon) = current_time(p.sol)
SymbolicIndexingInterface.get_history_function(p::SavedObservationProvider) =
    get_history_function(p.sol)
SymbolicIndexingInterface.get_parameter_timeseries_collection(p::SavedObservationProvider) =
    get_parameter_timeseries_collection(p.sol)

function SymbolicIndexingInterface.state_values(p::SavedObservationProvider)
    vals = state_values(p.sol)
    return map(eachindex(vals)) do i
        _wrap_saved_slot(vals[i], _to_slot_index(vals, i), p.sol)
    end
end
function SymbolicIndexingInterface.state_values(p::SavedObservationProvider, i::Integer)
    return _wrap_saved_slot(state_values(p.sol, i), Int(i), p.sol)
end
function SymbolicIndexingInterface.state_values(p::SavedObservationProvider, i::CartesianIndex)
    slot = i isa CartesianIndex{1} ? Int(only(Tuple(i))) :
        _to_slot_index(hasfield(typeof(p.sol), :u) ? p.sol.u : state_values(p.sol), i)
    return _wrap_saved_slot(state_values(p.sol, i), slot, p.sol)
end
SymbolicIndexingInterface.state_values(p::SavedObservationProvider, ::Colon) = state_values(p)

struct SavedSolutionGetter{G}
    getter::G
end

(g::SavedSolutionGetter)(sol::AbstractTimeseriesSolution, args...) =
    g.getter(SavedObservationProvider(sol), args...)
(g::SavedSolutionGetter)(prob, args...) = g.getter(prob, args...)

function _has_saved_observed(sol, sym)
    st = symbolic_type(sym)
    if st === ScalarSymbolic()
        return is_observed(sol, sym) &&
            ContinuousTimeseries() in get_all_timeseries_indexes(sol, sym)
    elseif st === ArraySymbolic()
        if is_variable(sol, sym) || is_parameter(sol, sym)
            return false
        elseif is_observed(sol, sym)
            return ContinuousTimeseries() in get_all_timeseries_indexes(sol, sym)
        end
        return any(Base.Fix1(_has_saved_observed, sol), sym)
    elseif sym isa Union{AbstractArray, Tuple, NamedTuple}
        return any(Base.Fix1(_has_saved_observed, sol), sym)
    end
    return false
end

function observed_state(provider, raw_values)
    values = _unwrap_saved_slot(raw_values)
    slot = _saved_slot_index(raw_values)
    sol = _saved_slot_sol(raw_values, symbolic_container(provider))
    original = state_values(provider.sol.prob)
    original === nothing && return nothing
    if length(provider.positions) == length(original)
        provider.compact || return values
        # A complete observation can keep its concrete array type.
        if size(values) == size(original) && all(i -> provider.positions[i] == i, eachindex(original))
            return values
        end
        return map(i -> values[provider.positions[i]], LinearIndices(original))
    end
    return SavedStateView{
        eltype(values), ndims(original), typeof(values), typeof(provider), typeof(sol), typeof(slot),
    }(
        values, provider, sol, size(original), slot
    )
end

function _saved_ad_context(sol::AbstractTimeseriesSolution, sym, j::Integer)
    provider = saved_symbol_provider(sol, true)
    provider isa SavedSymbolProvider || return nothing
    i_raw = symbolic_type(sym) != NotSymbolic() ? variable_index(sol, sym) : sym
    if i_raw !== nothing
        i = symbolic_type(sym) != NotSymbolic() ? variable_index(provider, sym) : sym
        return (; is_observed = false, index = i)
    end
    obsfn = SymbolicIndexingInterface.observed(provider.sol, sym)
    is_sc_expr = sym isa Expr &&
        get_root_indp(provider.sol.prob) isa SymbolicIndexingInterface.SymbolCache
    is_sc_expr && check_expression_states(provider, sym)
    return (; is_observed = true, obsfn, provider, slot = Int(j), is_sc_expr)
end

function _saved_ad_state(provider::SavedSymbolProvider, u, slot::Int, sol, is_sc_expr::Bool)
    if is_sc_expr
        original = state_values(provider.sol.prob)
        if original isa AbstractVector
            indices = get_saved_state_idxs(get_saved_subsystem(provider.sol))
            return isempty(indices) ? copy(original) :
                remake_buffer(provider.sol, original, indices, u isa Number ? [u] : u)
        end
    end
    return observed_state(provider, _wrap_saved_slot(u, slot, sol))
end

function check_expression_states(provider, sym)
    if sym isa Expr
        foreach(Base.Fix1(check_expression_states, provider), sym.args)
    elseif sym isa Symbol && is_variable(provider.sol, sym)
        variable_index(provider, sym)
    end
    return nothing
end

function SymbolicIndexingInterface.observed(provider::SavedSymbolProvider, sym)
    f = SymbolicIndexingInterface.observed(provider.sol, sym)
    # A SymbolCache expression lists its dependencies explicitly. Check them
    # once so a user-supplied expression evaluator can dispatch on the
    # original concrete state type even when only some states were saved.
    if sym isa Expr && get_root_indp(provider.sol.prob) isa SymbolicIndexingInterface.SymbolCache
        check_expression_states(provider, sym)
        provider.compact || return (u, args...) -> f(_unwrap_saved_slot(u), args...)
        original = state_values(provider.sol.prob)
        if original isa AbstractVector
            indices = get_saved_state_idxs(get_saved_subsystem(provider.sol))
            return (u, args...) -> begin
                raw = _unwrap_saved_slot(u)
                data = isempty(indices) ? copy(original) :
                    remake_buffer(provider.sol, original, indices, raw isa Number ? [raw] : raw)
                f(data, args...)
            end
        end
    end
    return (u, args...) -> f(observed_state(provider, u), args...)
end

function SymbolicIndexingInterface.getsym(sol::AbstractTimeseriesSolution, sym; kwargs...)
    provider = saved_symbol_provider(sol, false)
    getter = invoke(getsym, Tuple{Any, Any}, provider, sym; kwargs...)
    if provider isa SavedSymbolProvider && _has_saved_observed(sol, sym)
        original = state_values(provider.sol.prob)
        if original !== nothing && length(provider.positions) != length(original)
            return SavedSolutionGetter(getter)
        end
    end
    return getter
end

for fn in [
        is_timeseries_parameter, timeseries_parameter_index,
        with_updated_parameter_timeseries_values, get_saveable_values,
    ]
    fname = nameof(fn)
    mod = parentmodule(fn)

    @eval function $(mod).$(fname)(sol::AbstractTimeseriesSolution, args...)
        ss = get_saved_subsystem(sol)
        return if ss === nothing
            $(fn)(symbolic_container(sol), args...)
        else
            $(fn)(SavedSubsystemWithFallback(ss, symbolic_container(sol)), args...)
        end
    end
end

function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        sol::AbstractTimeseriesSolution, params::DespecializedParameters, args...
    )
    updated = with_updated_parameter_timeseries_values(sol, params.params, args...)
    return DespecializedParameters(updated)
end

function SymbolicIndexingInterface.state_values(sol::AbstractTimeseriesSolution, i)
    ss = get_saved_subsystem(sol)
    ss === nothing && return sol.u[i]

    original = state_values(sol.prob)
    saved = sol.u[i]
    if !(saved isa AbstractArray)
        saved = [saved]
    end
    idxs = similar(saved, eltype(keys(ss.state_map)))
    for (k, v) in ss.state_map
        idxs[v] = k
    end
    replaced = remake_buffer(sol, original, idxs, saved)
    return replaced
end

function SymbolicIndexingInterface.state_values(sol::AbstractTimeseriesSolution)
    ss = get_saved_subsystem(sol)
    ss === nothing && return sol.u
    return map(Base.Fix1(state_values, sol), eachindex(sol.u))
end

# Ambiguity resolution
function SymbolicIndexingInterface.state_values(sol::AbstractTimeseriesSolution, ::Colon)
    return state_values(sol)
end

Base.@propagate_inbounds function Base.getindex(A::AbstractTimeseriesSolution, ::Colon)
    return A.u[:]
end

Base.@propagate_inbounds function Base.getindex(A::AbstractNoTimeSolution, sym)
    if sym === solvedvariables
        return getindex(A, variable_symbols(A))
    elseif sym === allvariables
        return getindex(A, all_variable_symbols(A))
    elseif is_parameter(A, sym)
        error("Indexing with parameters is deprecated. Use `sol.ps[$sym]` for parameter indexing.")
    end
    return getsym(A, sym)(A)
end

Base.@propagate_inbounds function Base.getindex(
        A::AbstractNoTimeSolution, sym::Union{AbstractArray, Tuple}
    )
    if symbolic_type(sym) == NotSymbolic() && any(x -> is_parameter(A, x), sym) ||
            is_parameter(A, sym)
        error("Indexing with parameters is deprecated. Use `sol.ps[$sym]` for parameter indexing.")
    end
    return getsym(A, sym)(A)
end

function observed(A::AbstractTimeseriesSolution, sym, i::Int)
    return getobserved(A)(sym, A[i], parameter_values(A), A.t[i])
end

function observed(A::AbstractTimeseriesSolution, sym, i::AbstractArray{Int})
    return getobserved(A).((sym,), A.u[i], (parameter_values(A),), A.t[i])
end

function observed(A::AbstractTimeseriesSolution, sym, i::Colon)
    return getobserved(A).((sym,), A.u, (parameter_values(A),), A.t)
end

function observed(A::AbstractNoTimeSolution, sym)
    return getobserved(A)(sym, A.u, parameter_values(A))
end

## AbstractTimeseriesSolution Interface

function Base.summary(io::IO, A::AbstractTimeseriesSolution)
    type_color, no_color = get_colorizers(io)
    return print(
        io,
        type_color, nameof(typeof(A)),
        no_color, " with uType ",
        type_color, eltype(A.u),
        no_color, " and tType ",
        type_color, eltype(A.t), no_color
    )
end

function Base.show(io::IO, m::MIME"text/plain", A::AbstractTimeseriesSolution)
    println(io, string("retcode: ", A.retcode))
    println(io, string("Interpolation: "), interp_summary(A.interp))
    print(io, "t: ")
    show(io, m, A.t)
    println(io)
    print(io, "u: ")
    return show(io, m, A.u)
end


function Base.show(io::IO, m::MIME"text/plain", A::AbstractPDESolution)
    println(io, string("retcode: ", A.retcode))
    print(io, "t: ")
    show(io, m, A.t)
    println(io)
    print(io, "u: ")
    return show(io, m, A.u)
end

DEFAULT_PLOT_FUNC(x, y) = (x, y)
DEFAULT_PLOT_FUNC(x, y, z) = (x, y, z) # For v0.5.2 bug

"""
    isdenseplot(sol)

Return whether plotting `sol` should evaluate its interpolation densely.

Solution packages may extend this for a concrete solution type.
"""
function isdenseplot(sol)
    return (sol.dense || sol.prob isa AbstractDiscreteProblem) &&
        !(sol isa AbstractRODESolution) &&
        !(
        hasfield(typeof(sol), :interp) &&
            sol.interp isa SensitivityInterpolation
    )
end

"""
    $(TYPEDSIGNATURES)

Given the first element in a timeseries solution, return an `AbstractArray` of
indices that can be plotted as continuous variables. This is useful for systems
that store auxiliary variables in the state vector which are not meant to be
used for plotting.
"""
plottable_indices(x::AbstractArray) = 1:length(x)
plottable_indices(x::Number) = 1

@recipe function f(
        sol::AbstractTimeseriesSolution;
        plot_analytic = false,
        denseplot = isdenseplot(sol),
        plotdensity = min(
            Int(1.0e5),
            sol.tslocation == 0 ?
                (
                    sol.prob isa AbstractDiscreteProblem ?
                    max(1000, 100 * length(sol.t)) :
                    max(1000, 10 * length(sol.t))
                ) :
                1000 * sol.tslocation
        ), plotat = nothing,
        tspan = nothing,
        vars = nothing, idxs = nothing
    )
    if vars !== nothing
        Base.depwarn(
            "To maintain consistency with solution indexing, keyword argument vars will be removed in a future version. Please use keyword argument idxs instead.",
            :f; force = true
        )
        (idxs !== nothing) &&
            error("Simultaneously using keywords vars and idxs is not supported. Please only use idxs.")
        idxs = vars
    end

    if plot_analytic && (sol.u_analytic === nothing)
        throw(ArgumentError("No analytic solution was found but `plot_analytic` was set to `true`."))
    end

    idxs = idxs === nothing ? plottable_indices(sol.u[1]) : idxs
    if !(idxs isa Union{Tuple, AbstractArray})
        vars = interpret_vars([idxs], sol)
    else
        vars = interpret_vars(idxs, sol)
    end
    disc_vars = Tuple[]
    cont_vars = Tuple[]
    for var in vars
        tsidxs = union(
            var[2] === 0 ? () : get_all_timeseries_indexes(sol, var[2]),
            get_all_timeseries_indexes(sol, var[3])
        )
        if ContinuousTimeseries() in tsidxs || isempty(tsidxs)
            push!(cont_vars, var)
        else
            push!(disc_vars, (var..., only(tsidxs)))
        end
    end
    idxs = identity.(cont_vars)
    vars = identity.(cont_vars)
    tdir = sign(sol.t[end] - sol.t[1])
    xflip --> tdir < 0
    seriestype --> :path
    # Avoid creating a redundant series when we're only plotting discrete variables
    if !(idxs isa Union{AbstractArray, Tuple} && isempty(idxs)) || isempty(disc_vars)
        @series begin
            if idxs isa Union{AbstractArray, Tuple} && isempty(idxs)
                label --> nothing
                ([], [])
            else
                tscale = get(plotattributes, :xscale, :identity)
                plot_vecs,
                    labels = diffeq_to_arrays(
                    sol, plot_analytic, denseplot,
                    plotdensity, tspan, vars, tscale, plotat
                )

                # Special case labels when idxs = (:x,:y,:z) or (:x) or [:x,:y] ...
                if idxs isa Tuple && vars[1][1] === DEFAULT_PLOT_FUNC
                    val = hasname(vars[1][2]) ? String(getname(vars[1][2])) : vars[1][2]
                    if val isa Integer
                        if val == 0
                            val = "t"
                        else
                            val = "u[$val]"
                        end
                    end
                    xguide --> val
                    val = hasname(vars[1][3]) ? String(getname(vars[1][3])) : vars[1][3]
                    if val isa Integer
                        if val == 0
                            val = "t"
                        else
                            val = "u[$val]"
                        end
                    end
                    yguide --> val
                    if length(idxs) > 2
                        val = hasname(vars[1][4]) ? String(getname(vars[1][4])) : vars[1][4]
                        if val isa Integer
                            if val == 0
                                val = "t"
                            else
                                val = "u[$val]"
                            end
                        end
                        zguide --> val
                    end
                end

                if (
                        !any(!isequal(NotSymbolic()), symbolic_type.(getindex.(vars, 1))) &&
                            getindex.(vars, 1) == zeros(length(vars))
                    ) ||
                        (
                        !any(!isequal(NotSymbolic()), symbolic_type.(getindex.(vars, 2))) &&
                            getindex.(vars, 2) == zeros(length(vars))
                    ) ||
                        all(t -> Symbol(t) == getindepsym_defaultt(sol), getindex.(vars, 1)) ||
                        all(t -> Symbol(t) == getindepsym_defaultt(sol), getindex.(vars, 2))
                    xguide --> "$(getindepsym_defaultt(sol))"
                end
                if length(vars[1]) >= 3 &&
                        (
                        (
                            !any(!isequal(NotSymbolic()), symbolic_type.(getindex.(vars, 3))) &&
                                getindex.(vars, 3) == zeros(length(vars))
                        ) ||
                            all(t -> Symbol(t) == getindepsym_defaultt(sol), getindex.(vars, 3))
                    )
                    yguide --> "$(getindepsym_defaultt(sol))"
                end
                if length(vars[1]) >= 4 &&
                        (
                        (
                            !any(!isequal(NotSymbolic()), symbolic_type.(getindex.(vars, 4))) &&
                                getindex.(vars, 4) == zeros(length(vars))
                        ) ||
                            all(t -> Symbol(t) == getindepsym_defaultt(sol), getindex.(vars, 4))
                    )
                    zguide --> "$(getindepsym_defaultt(sol))"
                end

                if (
                        !any(!isequal(NotSymbolic()), symbolic_type.(getindex.(vars, 2))) &&
                            getindex.(vars, 2) == zeros(length(vars))
                    ) ||
                        all(t -> Symbol(t) == getindepsym_defaultt(sol), getindex.(vars, 2))
                    if tspan === nothing
                        if tdir > 0
                            xlims --> (sol.t[1], sol.t[end])
                        else
                            xlims --> (sol.t[end], sol.t[1])
                        end
                    else
                        xlims --> (tspan[1], tspan[end])
                    end
                end

                label --> reshape(labels, 1, length(labels))
                (plot_vecs...,)
            end
        end
    end
    for (func, xvar, yvar, tsidx) in disc_vars
        partition = sol.discretes[tsidx]
        ts = current_time(partition)
        if tspan !== nothing
            tstart, tend = tspan_indices(ts, tspan)
            if tstart > tend
                continue
            end
        else
            tstart = firstindex(ts)
            tend = lastindex(ts)
        end
        ts = ts[tstart:tend]

        if symbolic_type(xvar) == NotSymbolic() && xvar == 0
            xvar = only(independent_variable_symbols(sol))
        end
        xvals = sol(ts; idxs = xvar).u
        # xvals = getsym(sol, xvar)(sol, tstart:tend)
        yvals = getp(sol, yvar)(sol, tstart:tend)
        tmpvals = map(func, xvals, yvals)
        xvals = getindex.(tmpvals, 1)
        yvals = getindex.(tmpvals, 2)
        # Scatterplot of points
        @series begin
            seriestype := :line
            linestyle --> :dash
            markershape --> :o
            markersize --> repeat([2, 0], length(ts) - 1)
            markeralpha --> repeat([1, 0], length(ts) - 1)
            label --> string(hasname(yvar) ? getname(yvar) : yvar)

            x = vec([xvals[1:(end - 1)]'; xvals[2:end]'])
            y = repeat(yvals, inner = 2)[1:(end - 1)]
            x, y
        end
    end
end

"""
    $(TYPEDSIGNATURES)

Return the first and last index of the sorted time vector `t` whose times lie within
`tspan`. `tspan` and `t` may run in either time direction. The returned range is empty
if no time point lies within `tspan`.
"""
function tspan_indices(t, tspan)
    lo, hi = minmax(tspan[1], tspan[end])
    if length(t) > 1 && t[end] < t[1]
        return searchsortedfirst(t, hi; rev = true), searchsortedlast(t, lo; rev = true)
    else
        return searchsortedfirst(t, lo), searchsortedlast(t, hi)
    end
end

function diffeq_to_arrays(
        sol, plot_analytic, denseplot, plotdensity, tspan,
        vars, tscale, plotat
    )
    last_idx = sol.tslocation == 0 ? lastindex(sol.t) : sol.tslocation
    if tspan === nothing
        start_idx = firstindex(sol.t)
        end_idx = last_idx
    else
        start_idx, end_idx = tspan_indices(sol.t, tspan)
        end_idx = min(end_idx, last_idx)
    end

    # determine type of spacing for plot
    densetspacer = if tscale in [:ln, :log10, :log2]
        (start, stop, n) -> exp10.(range(log10(start), stop = log10(stop), length = n))
    else
        (start, stop, n) -> range(start; stop, length = n)
    end

    if plotat !== nothing
        plott = plotat
        plot_analytic_timeseries = nothing
    elseif denseplot
        # Generate the points from the plot from dense function
        if sol isa AbstractAnalyticalSolution
            tspan = sol.prob.tspan
            plott = collect(densetspacer(tspan[1], tspan[end], plotdensity))
        elseif tspan === nothing
            plott = collect(densetspacer(sol.t[start_idx], sol.t[end_idx], plotdensity))
        else
            plott = collect(densetspacer(tspan[1], tspan[end], plotdensity))
        end
        if plot_analytic
            if sol.prob.f isa Tuple
                plot_analytic_timeseries = [
                    sol.prob.f[1].analytic(
                        sol.prob.u0, sol.prob.p,
                        t
                    ) for t in plott
                ]
            else
                plot_analytic_timeseries = [
                    sol.prob.f.analytic(sol.prob.u0, sol.prob.p, t)
                        for t in plott
                ]
            end
        else
            plot_analytic_timeseries = nothing
        end
    else
        # Plot for sparse output: use the timeseries itself
        plott = sol.t[start_idx:end_idx]
        if isempty(plott)
            throw(
                ArgumentError(
                    "The solution has no saved time points within `tspan = $(tspan)`. Use `denseplot = true` or `plotat` to plot the interpolation over this interval instead."
                )
            )
        end
        if plot_analytic
            plot_analytic_timeseries = sol.u_analytic[start_idx:end_idx]
        else
            plot_analytic_timeseries = nothing
        end
    end

    return plot_vecs,
        labels = solplot_vecs_and_labels(
        vars, plott, sol,
        plot_analytic, plot_analytic_timeseries
    )
end

function interpret_vars(vars, sol)
    if vars === nothing
        # Default: plot all timeseries
        if sol[:, 1] isa Union{Tuple, AbstractArray}
            vars = collect((DEFAULT_PLOT_FUNC, 0, i) for i in plot_indices(sol[:, 1]))
        else
            vars = [(DEFAULT_PLOT_FUNC, 0, 1)]
        end
    end

    if vars isa Base.Integer
        vars = [(DEFAULT_PLOT_FUNC, 0, vars)]
    end

    if vars isa AbstractArray
        # If list given, its elements should be tuples, or we assume x = time
        tmp = Tuple[]
        for x in vars
            if x isa Tuple
                if x[1] isa Int
                    push!(tmp, tuple(DEFAULT_PLOT_FUNC, x...))
                else
                    push!(tmp, x)
                end
            else
                push!(tmp, (DEFAULT_PLOT_FUNC, 0, x))
            end
        end
        vars = tmp
    end

    if vars isa Tuple
        # If tuple given...
        if vars[end - 1] isa AbstractArray
            if vars[end] isa AbstractArray
                # If both axes are lists we zip (will fail if different lengths)
                vars = collect(
                    zip(
                        [DEFAULT_PLOT_FUNC for i in eachindex(vars[end - 1])],
                        vars[end - 1], vars[end]
                    )
                )
            else
                # Just the x axis is a list
                vars = [(DEFAULT_PLOT_FUNC, x, vars[end]) for x in vars[end - 1]]
            end
        else
            if vars[2] isa AbstractArray
                # Just the y axis is a list
                vars = [(DEFAULT_PLOT_FUNC, vars[end - 1], y) for y in vars[end]]
            else
                # Both axes are numbers
                if vars[1] isa Int || symbolic_type(vars[1]) != NotSymbolic()
                    vars = [tuple(DEFAULT_PLOT_FUNC, vars...)]
                else
                    vars = [vars]
                end
            end
        end
    end

    # Here `vars` should be a list of tuples (x, y).
    @assert(typeof(vars) <: AbstractArray)
    @assert(eltype(vars) <: Tuple)
    return vars
end

function add_labels!(labels, x, dims, sol, strs)
    if ((x[2] isa Integer && x[2] == 0) || isequal(x[2], getindepsym_defaultt(sol))) &&
            dims == 2 && x[1] === DEFAULT_PLOT_FUNC
        push!(labels, strs[end])
    elseif x[1] !== DEFAULT_PLOT_FUNC
        push!(labels, "f($(join(strs, ',')))")
    else
        push!(labels, "($(join(strs, ',')))")
    end
    return labels
end

function add_analytic_labels!(labels, x, dims, sol, strs)
    if ((x[2] isa Integer && x[2] == 0) || isequal(x[2], getindepsym_defaultt(sol))) &&
            dims == 2 && x[1] === DEFAULT_PLOT_FUNC
        push!(labels, "True $(strs[end])")
    elseif x[1] !== DEFAULT_PLOT_FUNC
        push!(labels, "True f($(join(strs, ',')))")
    else
        push!(labels, "True ($(join(strs, ',')))")
    end
    return labels
end

function solplot_vecs_and_labels(
        vars, plott, sol, plot_analytic,
        plot_analytic_timeseries
    )
    plot_vecs = []
    labels = String[]
    dims = 0
    varsyms = variable_symbols(sol)
    batch_symbolic_vars = []
    for x in vars
        for j in 2:length(x)
            if (x[j] isa Integer && x[j] == 0) || isequal(x[j], getindepsym_defaultt(sol))
            else
                push!(batch_symbolic_vars, x[j])
            end
        end
    end
    batch_symbolic_vars = identity.(batch_symbolic_vars)
    indexed_solution = sol(plott; idxs = batch_symbolic_vars)
    idxx = 0
    for x in vars
        tmp = []
        strs = String[]
        for j in 2:length(x)
            if (x[j] isa Integer && x[j] == 0) || isequal(x[j], getindepsym_defaultt(sol))
                push!(tmp, plott)
                push!(strs, "t")
            else
                idxx += 1
                push!(tmp, indexed_solution[idxx, :])
                if !isempty(varsyms) && x[j] isa Integer
                    push!(strs, String(getname(varsyms[x[j]])))
                elseif hasname(x[j])
                    push!(strs, String(getname(x[j])))
                else
                    push!(strs, "u[$(x[j])]")
                end
            end
        end

        f = x[1]

        tmp = map(f, tmp...)
        series_dims = length(tmp[1])
        if isempty(plot_vecs)
            dims = series_dims
        elseif series_dims != dims
            throw(
                ArgumentError(
                    "Plot idxs series must all have the same output dimension, but got $dims and $series_dims. " *
                        "Output dimension is the number of coordinates returned by each series transform " *
                        "(e.g. `(t, u)` is 2-D), not the number of input indices in the idxs tuple."
                )
            )
        end

        tmp = tuple((getindex.(tmp, i) for i in eachindex(tmp[1]))...)
        for i in eachindex(tmp)
            if length(plot_vecs) < i
                push!(plot_vecs, [])
            end
            push!(plot_vecs[i], tmp[i])
        end
        add_labels!(labels, x, dims, sol, strs)
    end

    if plot_analytic
        for x in vars
            tmp = []
            strs = String[]
            for j in 2:length(x)
                if (x[j] isa Integer && x[j] == 0)
                    push!(tmp, plott)
                    push!(strs, "t")
                elseif isequal(x[j], getindepsym_defaultt(sol))
                    push!(tmp, plott)
                    push!(strs, String(getname(x[j])))
                elseif x[j] == 1 && !(sol[:, 1] isa Union{AbstractArray, ArrayPartition})
                    push!(tmp, plot_analytic_timeseries)
                    if !isempty(varsyms) && x[j] isa Integer
                        push!(strs, String(getname(varsyms[x[j]])))
                    elseif hasname(x[j])
                        push!(strs, String(getname(x[j])))
                    else
                        push!(strs, "u[$(x[j])]")
                    end
                else
                    _tmp = Vector{eltype(sol.u[1])}(undef, length(plot_analytic_timeseries))
                    for n in 1:length(plot_analytic_timeseries)
                        _tmp[n] = plot_analytic_timeseries[n][x[j]]
                    end
                    push!(tmp, _tmp)
                    if !isempty(varsyms) && x[j] isa Integer
                        push!(strs, String(getname(varsyms[x[j]])))
                    elseif hasname(x[j])
                        push!(strs, String(getname(x[j])))
                    else
                        push!(strs, "u[$(x[j])]")
                    end
                end
            end
            f = x[1]
            tmp = map(f, tmp...)
            tmp = tuple((getindex.(tmp, i) for i in eachindex(tmp[1]))...)
            for i in eachindex(tmp)
                push!(plot_vecs[i], tmp[i])
            end
            add_analytic_labels!(labels, x, dims, sol, strs)
        end
    end
    plot_vecs = [hcat(x...) for x in plot_vecs]
    return plot_vecs, labels
end

plot_indices(A::AbstractArray) = eachindex(A)
plot_indices(A::ArrayPartition) = eachindex(A)
