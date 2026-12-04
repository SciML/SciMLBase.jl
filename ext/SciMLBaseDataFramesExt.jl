module SciMLBaseDataFramesExt

using SciMLBase:
    AbstractTimeseriesSolution, EnsembleSolution, get_saved_state_idxs, get_saved_subsystem
using SymbolicIndexingInterface: state_values, variable_symbols
import DataFrames: DataFrame

function saved_component_layout(trajectory, states)
    array_state = isempty(states) ? eltype(states) <: AbstractArray : first(states) isa AbstractArray
    symbols = collect(variable_symbols(trajectory))
    subsystem = get_saved_subsystem(trajectory)
    if subsystem !== nothing
        mapping = subsystem.state_map
        original_indices = if mapping isa AbstractVector
            mapping
        elseif length(mapping) == 1
            # An integer scalar save_idxs stores the original index as its map value.
            original, saved = only(mapping)
            [saved == 1 ? original : saved]
        else
            get_saved_state_idxs(subsystem)
        end
        if array_state && length(original_indices) == 1
            # A scalar selection can save an entire array-valued component.
            initial = state_values(trajectory.prob)
            if initial isa AbstractArray
                component_type = typeof(initial[only(original_indices)])
                array_state = !(eltype(states) <: component_type)
            end
        end
        isempty(symbols) || return Symbol.(symbols[original_indices]), array_state
        names = array_state ? [Symbol("value", i) for i in eachindex(original_indices)] : (:value,)
        return names, array_state
    end
    isempty(symbols) || return Symbol.(symbols), array_state
    array_state || return (:value,), false
    layout = isempty(states) ? state_values(trajectory.prob) : first(states)
    layout isa AbstractArray || throw(ArgumentError("cannot determine the unsaved trajectory's state layout"))
    return [Symbol("value", i) for i in 1:length(layout)], true
end

"""
    DataFrame(ensemble::EnsembleSolution; idxs, copycols = true)

Export selected components from saved trajectories that share a time grid.
Select components by one-based position in the saved state or by their names.
Names follow the saved-subsystem mapping when available. Without that mapping,
the saved state must follow the trajectory's symbolic variable order.
The frame has a `timestamp` column followed by `sol i: component` columns
for each trajectory in order.
"""
function DataFrame(
        ensemble::EnsembleSolution{T, N, S};
        idxs::Union{Nothing, AbstractVector} = nothing,
        copycols::Union{Nothing, Bool} = nothing
    ) where {T, N, S <: AbstractVector{<:AbstractTimeseriesSolution}}
    if isnothing(idxs)
        return invoke(DataFrame, Tuple{Any}, ensemble; copycols)
    end

    trajectories = ensemble.u
    isempty(trajectories) && throw(ArgumentError("ensemble must contain at least one trajectory"))
    times = first(trajectories).t
    all(trajectory -> trajectory.t == times, trajectories) ||
        throw(ArgumentError("ensemble trajectories must have shared saved times"))

    columns = Pair{Symbol, AbstractVector}[:timestamp => times]
    if !isempty(idxs)
        for (i, trajectory) in enumerate(trajectories)
            states = trajectory.u
            component_names, array_state = saved_component_layout(trajectory, states)
            for idx in idxs
                component = idx isa Integer ? idx : findfirst(isequal(idx), component_names)
                isnothing(component) && throw(ArgumentError("unknown component: $idx"))
                name = component_names[component]
                values = array_state ? [state[component] for state in states] : collect(states)
                push!(columns, Symbol("sol ", i, ": ", name) => values)
            end
        end
    end
    return DataFrame(columns; copycols = something(copycols, true))
end

end
