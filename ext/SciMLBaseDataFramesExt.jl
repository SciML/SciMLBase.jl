module SciMLBaseDataFramesExt

using SciMLBase: AbstractTimeseriesSolution, EnsembleSolution
import DataFrames: DataFrame
import Tables

"""
    DataFrame(ensemble::EnsembleSolution; idxs, copycols = true)

Export selected components from saved trajectories that share a time grid.
Select components by one-based index or by their Tables column names.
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
            rows = Tables.rows(trajectory)
            component_names = Base.tail(Tables.schema(rows).names)
            for idx in idxs
                name = idx isa Integer ? component_names[idx] : idx
                name in component_names || throw(ArgumentError("unknown component: $idx"))
                values = [Tables.getcolumn(row, name) for row in rows]
                push!(columns, Symbol("sol ", i, ": ", name) => values)
            end
        end
    end
    return DataFrame(columns; copycols = something(copycols, true))
end

end
