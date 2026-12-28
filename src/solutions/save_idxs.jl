#=
(Symbolic) save_idxs interface:

Allows symbolically indexing solutions where a subset of the variables are saved.

To implement this interface, the solution must store a `SavedSubsystem` if it contains a
subset of all timeseries variables. The `get_saved_subsystem` function must be implemented
to return the `SavedSubsystem` if present and `nothing` otherwise.

The solution must forward `is_timeseries_parameter`, `timeseries_parameter_index`,
`with_updated_parameter_timeseries_values` and `get_saveable_values` to
`SavedSubsystemWithFallback(sol.saved_subsystem, symbolic_container(sol))`.

Additionally, it must implement `state_values` to always return the full state vector, using
the `SciMLProblem`'s `u0` as a reference, and updating the saved values in it.

See the implementation for `ODESolution` as a reference.
=#

"""
    get_saved_subsystem(sol) -> Union{SavedSubsystem, Nothing}

Return the saved-subsystem metadata carried by a solution with symbolic or
partial `save_idxs`.

Concrete time-series solution types that store only a subset of symbolic states
or time-series parameters should provide a `saved_subsystem` field or overload
this function to return the corresponding [`SavedSubsystem`](@ref). Return
`nothing` when the solution saved the full symbolic state, when the problem has
no symbolic index provider, or when no symbolic subset metadata is required.

Solution indexing code uses this hook to decide whether symbolic queries should
be forwarded directly to `symbolic_container(sol)` or through
[`SavedSubsystemWithFallback`](@ref).
"""
get_saved_subsystem(_) = nothing

struct VectorTemplate
    type::DataType
    size::Int
end

struct TupleOfArraysWrapper{T}
    x::T
end

function TupleOfArraysWrapper(vt::Vector{VectorTemplate})
    return TupleOfArraysWrapper(Tuple(map(t -> Vector{t.type}(undef, t.size), vt)))
end

function Base.getindex(t::TupleOfArraysWrapper, i::Tuple{Int, Int})
    return t.x[i[1]][i[2]]
end

function Base.setindex!(t::TupleOfArraysWrapper, val, i::Tuple{Int, Int})
    return t.x[i[1]][i[2]] = val
end

function as_diffeq_array(vt::Vector{VectorTemplate}, t)
    return DiffEqArray(typeof(TupleOfArraysWrapper(vt))[], t, (1, 1))
end

"""
    get_root_indp(x)

Return the innermost symbolic index provider associated with `x`, or `nothing`
when no provider is available.

Solver and symbolic-problem wrappers use this query before dispatching symbolic
`remake` and initialization behavior. A wrapper that introduces a symbolic
container may specialize it to forward to the underlying problem or function.
The fallback returns `x`, which lets an explicit index provider participate
directly.

!!! warning "Developer API, not user API"
    This is a versioned hook for solver and symbolic-wrapper packages.

# Example
```julia
SciMLBase.get_root_indp(wrapper::MyProblemWrapper) =
    SciMLBase.get_root_indp(wrapper.prob)
```
"""
function get_root_indp(prob::AbstractSciMLProblem)
    return get_root_indp(prob.f)
end

function get_root_indp(f::T) where {T <: AbstractSciMLFunction}
    if hasfield(T, :sys)
        return f.sys
    elseif hasfield(T, :f) && f.f isa AbstractSciMLFunction
        return get_root_indp(f.f)
    else
        return nothing
    end
end

function get_root_indp(prob::LinearProblem)
    return get_root_indp(prob.f)
end

get_root_indp(prob::AbstractJumpProblem) = get_root_indp(prob.prob)

get_root_indp(x) = x

function get_root_indp(f::SymbolicLinearInterface)
    return get_root_indp(f.sys)
end

# Everything from this point on is public API

"""
    $(TYPEDSIGNATURES)

A representation of the symbolic subsystem saved in a solution.

`SavedSubsystem(indp, pobj, saved_idxs)` records how the saved values relate to
the original symbolic system described by the index provider `indp` and
parameter object `pobj`. `saved_idxs` may contain integer state indexes,
symbolic state variables, symbolic arrays of state variables, or symbolic
time-series parameters. Every symbolic entry must resolve to either a state
variable or a time-series parameter of `indp`; other symbolic entries are
rejected. Observed variables (quantities computed from the full state via
`observed`, not stored in `u`) are **not** supported in `save_idxs` yet and
raise a dedicated `ArgumentError` pointing at workarounds and
DifferentialEquations.jl#1036.

The object is stored on solution types when `save_idxs` omits part of the
symbolic state or time-series parameter set. It lets `sol[x]`, `state_values`,
and time-series parameter queries keep using the original symbols even though
the solution arrays contain only the saved subset.

The constructor returns `nothing` when no metadata is needed, including
`saved_idxs === nothing`, unavailable symbolic metadata, or requests that save
all state variables and all time-series parameters.

Solver-author contract:

  - Pass the returned object to `build_solution(...; saved_subsystem = ss)` when
    constructing a solution from symbolic `save_idxs`.
  - Store the object on concrete time-series solution types as
    `saved_subsystem`, or overload [`get_saved_subsystem`](@ref).
  - Forward symbolic time-series parameter operations through
    [`SavedSubsystemWithFallback`](@ref) when `saved_subsystem !== nothing`.
"""
struct SavedSubsystem{V, T, M, I, P, Q, C}
    """
    Mapping from original state indexes to saved positions. An index that
    appears more than once maps to its last saved position.
    """
    state_map::V
    """
    `Dict` mapping indexes of saved timeseries parameters in the parent system to
    corresponding `ParameterTimeseriesIndex`es in the save parameter timeseries.
    """
    timeseries_params_map::T
    """
    `Dict` mapping `ParameterTimeseriesIndex`es to indexes of parameters in the
    system. (`timeseries_parameter_index => parameter_index`)
    """
    timeseries_idx_to_param_idx::M
    """
    Set of timeseries indexes saved as-is. Integer state selections leave
    this as `nothing` and preserve the provider's time-series parameters.
    """
    identity_partitions::I
    """
    `Dict` mapping timeseries indexes to a vector of `VectorTemplate`s to use for storing
    that subsetted timeseries partition
    """
    timeseries_partition_templates::P
    """
    `Dict` mapping timeseries indexes to a vector of `ParameterTimeseriesIndex` in that
    partition. Only for saved partitions not in `identity_partitions`.
    """
    indexes_in_partition::Q
    """
    Map of timeseries indexes to the number of saved timeseries parameters in that
    partition.
    """
    partition_count::C
    """
    Ordered integer state selection when repetitions prevent reconstructing
    the complete order from `state_map`. Otherwise `nothing`.
    """
    repeated_state_idxs::Union{Nothing, Vector{Int}}
end

# Preserve the seven-argument constructors for existing solver adapters.
SavedSubsystem(v, t, m, i, p, q, c) = SavedSubsystem(v, t, m, i, p, q, c, nothing)
function SavedSubsystem{V, T, M, I, P, Q, C}(v, t, m, i, p, q, c) where {V, T, M, I, P, Q, C}
    return SavedSubsystem{V, T, M, I, P, Q, C}(v, t, m, i, p, q, c, nothing)
end

SavedSubsystem(indp, pobj, ::Nothing) = nothing

function SavedSubsystem(indp, pobj, idx::Int)
    _indp = get_root_indp(indp)
    if _indp === EMPTY_SYMBOLCACHE || _indp === nothing
        return nothing
    end
    state_map = Dict(1 => idx)
    return SavedSubsystem(state_map, nothing, nothing, nothing, nothing, nothing, nothing)
end

function SavedSubsystem(indp, pobj, saved_idxs::Union{AbstractArray, Tuple})
    _indp = get_root_indp(indp)
    if _indp === EMPTY_SYMBOLCACHE || _indp === nothing
        return nothing
    end
    if eltype(saved_idxs) == Int
        state_map = Dict{Int, Int}(v => k for (k, v) in enumerate(saved_idxs))
        # Keep the ordinary lookup table and its concrete type. Only a
        # selection with repeats needs an additional copy in saved order.
        repeated = length(state_map) == length(saved_idxs) ? nothing : vec(collect(Int, saved_idxs))
        return SavedSubsystem(
            state_map, nothing, nothing, nothing, nothing, nothing, nothing, repeated
        )
    end

    # array state symbolics must be scalarized
    saved_idxs = collect(
        Iterators.flatten(
            map(saved_idxs) do sym
                if symbolic_type(sym) == NotSymbolic()
                    (sym,)
                elseif sym isa AbstractArray && is_variable(indp, sym)
                    collect(sym)
                else
                    (sym,)
                end
            end
        )
    )

    saved_state_idxs = Int[]
    ts_idx_to_type_to_param_idx = Dict()
    ts_idx_to_count = Dict()
    num_ts_params = 0
    TParammapKeys = Union{}
    TParamIdx = Union{}
    timeseries_idx_to_param_idx = Dict()
    for var in saved_idxs
        if (idx = variable_index(indp, var)) !== nothing
            push!(saved_state_idxs, idx)
        elseif (idx = timeseries_parameter_index(indp, var)) !== nothing
            TParammapKeys = Base.promote_typejoin(TParammapKeys, typeof(idx))
            # increment total number of ts params
            num_ts_params += 1
            # get dict mapping type to idxs for this timeseries_idx
            buf = get!(() -> Dict(), ts_idx_to_type_to_param_idx, idx.timeseries_idx)
            # get type of parameter
            pidx = parameter_index(indp, var)
            timeseries_idx_to_param_idx[idx] = pidx
            TParamIdx = Base.promote_typejoin(TParamIdx, typeof(pidx))
            val = parameter_values(pobj, pidx)
            T = typeof(val)
            # get vector of idxs for this type
            buf = get!(() -> [], buf, T)
            # push to it
            push!(buf, idx)
            # update count of variables in this partition
            cnt = get(ts_idx_to_count, idx.timeseries_idx, 0)
            ts_idx_to_count[idx.timeseries_idx] = cnt + 1
        else
            throw(_invalid_save_idxs_symbol_error(indp, var))
        end
    end

    # type of timeseries_idxs
    Ttsidx = Union{}
    for k in keys(ts_idx_to_type_to_param_idx)
        Ttsidx = Base.promote_typejoin(Ttsidx, typeof(k))
    end

    # timeseries_idx to timeseries_parameter_index for all params
    all_ts_params = Dict()
    num_all_ts_params = 0
    for var in parameter_symbols(indp)
        if (idx = timeseries_parameter_index(indp, var)) !== nothing
            num_all_ts_params += 1
            buf = get!(() -> [], all_ts_params, idx.timeseries_idx)
            push!(buf, idx)
        end
    end

    save_all_states = length(saved_state_idxs) == length(variable_symbols(indp)) &&
        allunique(saved_state_idxs)
    save_all_tsparams = num_ts_params == num_all_ts_params
    if save_all_states && save_all_tsparams
        # if we're saving everything
        return nothing
    end
    if save_all_states
        sort!(saved_state_idxs)
        state_map = saved_state_idxs
    else
        state_map = Dict(saved_state_idxs .=> collect(eachindex(saved_state_idxs)))
    end
    repeated = length(state_map) == length(saved_state_idxs) ? nothing : saved_state_idxs

    if save_all_tsparams
        if isempty(ts_idx_to_type_to_param_idx)
            identity_partitions = ()
        else
            identity_partitions = Set{Ttsidx}(keys(ts_idx_to_type_to_param_idx))
        end
        return SavedSubsystem(
            state_map, nothing, nothing, identity_partitions, nothing, nothing, nothing, repeated
        )
    end

    if num_ts_params == 0
        return SavedSubsystem(state_map, nothing, nothing, (), nothing, nothing, nothing, repeated)
    end

    identitypartitions = Set{Ttsidx}()
    parammap = Dict()
    timeseries_partition_templates = Dict()
    TsavedParamIdx = ParameterTimeseriesIndex{Ttsidx, NTuple{2, Int}}
    indexes_in_partition = Dict{Ttsidx, Vector{TParammapKeys}}()
    for (tsidx, type_to_idxs) in ts_idx_to_type_to_param_idx
        if ts_idx_to_count[tsidx] == length(all_ts_params[tsidx])
            push!(identitypartitions, tsidx)
            continue
        end
        templates = VectorTemplate[]
        for (type, idxs) in type_to_idxs
            template = VectorTemplate(type, length(idxs))
            push!(templates, template)
            for (i, idx) in enumerate(idxs)
                pti = TsavedParamIdx(tsidx, (length(templates), i))
                parammap[idx] = pti

                buf = get!(() -> TsavedParamIdx[], indexes_in_partition, tsidx)
                push!(buf, idx)
            end
        end
        timeseries_partition_templates[tsidx] = templates
    end
    parammap = Dict{TParammapKeys, TsavedParamIdx}(parammap)
    timeseries_partition_templates = Dict{Ttsidx, Vector{VectorTemplate}}(timeseries_partition_templates)
    ts_idx_to_count = Dict{Ttsidx, Int}(ts_idx_to_count)
    timeseries_idx_to_param_idx = Dict{TParammapKeys, TParamIdx}(timeseries_idx_to_param_idx)
    return SavedSubsystem(
        state_map, parammap, timeseries_idx_to_param_idx, identitypartitions,
        timeseries_partition_templates, indexes_in_partition, ts_idx_to_count, repeated
    )
end

"""
    $(TYPEDSIGNATURES)

Return the original-system state indexes saved by a `SavedSubsystem`.

The returned vector is ordered like the saved state portion of the solution. It
does not include saved time-series parameters; when `save_idxs` selected only
time-series parameters, this returns an empty vector. Solver setup uses this
helper to translate symbolic `save_idxs` into the integer state indexes passed
to low-level save machinery.
"""
function get_saved_state_idxs(ss::SavedSubsystem)
    if ss.repeated_state_idxs !== nothing
        return copy(ss.repeated_state_idxs)
    end
    idxs = Vector{valtype(ss.state_map)}(undef, length(ss.state_map))
    for (k, v) in ss.state_map
        idxs[v] = k
    end
    return idxs
end

"""
    $(TYPEDEF)

A symbolic indexing adapter for subsetted solutions.

`SavedSubsystemWithFallback(saved_subsystem, fallback)` combines the subset map
with the original symbolic index provider. The `fallback` is returned from
`symbolic_container`, while time-series parameter queries are filtered and
renumbered through `saved_subsystem`.

Use this wrapper whenever a solution saved only part of the symbolic state or
time-series parameter set. It preserves the original symbolic names while
ensuring:

  - unsaved time-series parameters are reported as unavailable in the saved
    solution,
  - fully saved time-series partitions reuse the fallback representation, and
  - partially saved partitions allocate compact saved buffers and map updates
    back to the original parameter object.

The wrapper implements the time-series parameter hooks used by the
`SymbolicIndexingInterface`: `is_timeseries_parameter`,
`timeseries_parameter_index`, `create_parameter_timeseries_collection`,
`get_saveable_values`, and `with_updated_parameter_timeseries_values`.
"""
struct SavedSubsystemWithFallback{S <: SavedSubsystem, T}
    saved_subsystem::S
    fallback::T
end

function SymbolicIndexingInterface.symbolic_container(sswf::SavedSubsystemWithFallback)
    return sswf.fallback
end

function SymbolicIndexingInterface.is_timeseries_parameter(
        sswf::SavedSubsystemWithFallback, sym
    )
    return timeseries_parameter_index(sswf, sym) !== nothing
end

function SymbolicIndexingInterface.timeseries_parameter_index(
        sswf::SavedSubsystemWithFallback, sym
    )
    ss = sswf.saved_subsystem
    if symbolic_type(sym) == NotSymbolic()
        sym isa ParameterTimeseriesIndex || return nothing
        ss.identity_partitions === nothing && return sym
        sym.timeseries_idx in ss.identity_partitions && return sym
        ss.timeseries_params_map === nothing && return nothing
        return get(ss.timeseries_params_map, sym, nothing)
    end
    v = timeseries_parameter_index(sswf.fallback, sym)
    return timeseries_parameter_index(sswf, v)
end

# A buffer of a NamedTuple history whose clock cannot be read from its
# position, because a numbered clock without a buffer shifts the others.
# It is addressed by its name, falling back to its position for providers
# that only know the numbers of their clocks.
struct UnplacedClock{K <: Integer}
    name::Symbol
    position::K
    positional::Bool
end
UnplacedClock(name::Symbol, position::K) where {K <: Integer} = UnplacedClock{K}(name, position, false)
Base.:(==)(a::UnplacedClock, b::UnplacedClock) = a.name === b.name
Base.:(==)(a::UnplacedClock, b::Symbol) = a.name === b
Base.:(==)(a::Symbol, b::UnplacedClock) = b == a
Base.isequal(a::UnplacedClock, b::UnplacedClock) = a.name === b.name
Base.isequal(a::UnplacedClock, b::Symbol) = a == b
Base.isequal(a::Symbol, b::UnplacedClock) = b == a
Base.hash(a::UnplacedClock, h::UInt) = hash(a.name, h)

# A buffer of an aligned NamedTuple history for a numbered clock, retaining
# both its field name and its declared numeric key.
struct NamedClock{K <: Integer}
    name::Symbol
    key::K
    positional::Bool
end
NamedClock(name::Symbol, key::K) where {K <: Integer} = NamedClock{K}(name, key, false)
Base.:(==)(a::NamedClock, b::NamedClock) = a.key == b.key
Base.:(==)(a::NamedClock, b::Integer) = a.key == b
Base.:(==)(a::Integer, b::NamedClock) = b == a
Base.isequal(a::NamedClock, b::NamedClock) = isequal(a.key, b.key)
Base.isequal(a::NamedClock, b::Integer) = isequal(a.key, b)
Base.isequal(a::Integer, b::NamedClock) = isequal(b, a)
Base.hash(a::NamedClock, h::UInt) = hash(a.key, h)

const NamedOrUnplacedClock = Union{NamedClock, UnplacedClock}

# ParameterTimeseriesCollection iterates over buffers, while eachindex must
# expose their clock identifiers in the same order, even after projection.
struct SavedPartitionBuffers{K, N, V, L}
    ids::K
    names::N
    buffers::V
    index::L
end
function SavedPartitionBuffers(ids, names, buffers)
    lookup_keys = names === nothing ? ids : names
    index = Dict{Any, Int}()
    sizehint!(index, length(lookup_keys))
    for (i, k) in enumerate(lookup_keys)
        index[k] = i
    end
    return SavedPartitionBuffers(ids, names, buffers, index)
end
Base.eachindex(c::SavedPartitionBuffers) = c.ids
Base.length(c::SavedPartitionBuffers) = length(c.ids)
Base.iterate(c::SavedPartitionBuffers, args...) = iterate(c.buffers, args...)
function Base.getindex(c::SavedPartitionBuffers, id)
    if id isa UnplacedClock
        id = id.name
    elseif id isa NamedClock
        id = c.names === nothing ? id.key : id.name
    end
    if c.names !== nothing && !(id isa Symbol)
        # Delegate named slices to NamedTuple and positional indices to the vector.
        if id isa Union{Integer, AbstractArray{<:Integer}}
            return c.buffers[id]
        end
        return NamedTuple{c.names}(Tuple(c.buffers))[id]
    end
    i = get(c.index, id, 0)
    i == 0 && throw(KeyError(id))
    return c.buffers[i]
end

function partition_buffers(original, ids, buffers)
    names = if original isa NamedTuple
        keys(original)
    elseif original isa SavedPartitionBuffers
        original.names
    end
    names === nothing && isequal(ids, eachindex(buffers)) && return buffers
    return SavedPartitionBuffers(ids, names, buffers)
end

# The order of iteration need not match the order of the clock keys.
# Look up each buffer by its declared key for both interpolation and slicing.
function map_partition_buffers(f, discs::ParameterTimeseriesCollection)
    ids = eachindex(discs)
    ids isa AbstractVector || (ids = collect(ids))
    buffers = map(id -> f(discs[id]), ids)
    return partition_buffers(parent(discs), ids, buffers)
end

# Providers that only supply named history need not implement the
# symbolic parameter interface. In that case the names are the keys.
function parameter_symbols_or_nothing(sys)
    return try
        parameter_symbols(sys)
    catch err
        # The missing method may belong to a nested provider.
        err isa MethodError && err.f === symbolic_container || rethrow()
        nothing
    end
end

# A NamedTuple can be addressed either by name or by position. Use the
# clock identifier declared by the provider for each of its partitions.
function resolve_named_clocks(sys, history)
    history === nothing && return nothing
    original = parent(history)
    original isa NamedTuple || return history
    names = keys(original)
    ids = Union{Symbol, Integer, NamedClock, UnplacedClock}[names...]
    syms = parameter_symbols_or_nothing(sys)
    syms === nothing && (syms = ())
    numbered = named = false
    aligned = true
    declared = Set{Symbol}()
    numbered_keys = Dict{Int, Integer}()
    for sym in syms
        idx = timeseries_parameter_index(sys, sym)
        idx === nothing && continue
        key = idx.timeseries_idx
        if key isa Integer && !(key isa Bool)
            numbered = true
            # A clock can be inactive on this time span and have no buffer.
            # Then the position of a buffer need not be its clock number.
            checkbounds(Bool, ids, key) ? (numbered_keys[key] = key) : (aligned = false)
        elseif key isa Symbol
            named = true
            push!(declared, key)
        end
    end
    ps_raw = parameter_values(history)
    P = typeof(ps_raw isa DespecializedParameters ? ps_raw.params : ps_raw)
    if !aligned
        for (i, name) in enumerate(names)
            if name in declared
                ids[i] = name
            else
                pos_key = get(numbered_keys, i, i)
                V = eltype(state_values(original[i]))
                ids[i] = UnplacedClock(
                    name, pos_key, positional_only_update(sys, P, typeof(pos_key), V)
                )
            end
        end
    elseif numbered
        for (i, name) in enumerate(names)
            if name in declared
                ids[i] = name
            elseif haskey(numbered_keys, i)
                pos_key = numbered_keys[i]
                V = eltype(state_values(original[i]))
                ids[i] = NamedClock(
                    name, pos_key, positional_only_update(sys, P, typeof(pos_key), V)
                )
            elseif !named
                # A positional provider can also have internal partitions with no
                # matching symbolic parameter. Keep their positional update keys.
                V = eltype(state_values(original[i]))
                ids[i] = NamedClock(
                    name, i, positional_only_update(sys, P, typeof(i), V)
                )
            end
        end
    end
    buffers = SavedPartitionBuffers(ids, names, collect(values(original)))
    return ParameterTimeseriesCollection(buffers, parameter_values(history))
end

# Keep the raw history of a full solution identical to the provider's
# result. Integrators recreate it with the same concrete type on reinit!.
function interpolation_history(sol)
    history = get_parameter_timeseries_collection(sol)
    parent(history) isa NamedTuple || return history
    # A history-only solution need not have a problem. Look up the provider
    # first so solutions forwarding prob through getproperty still work.
    provider = try
        symbolic_container(sol)
    catch err
        missing_prob = @static if isdefined(Core, :FieldError)
            err isa Core.FieldError && err.type === typeof(sol) && err.field === :prob
        else
            err isa ErrorException && err.msg == "type $(nameof(typeof(sol))) has no field prob"
        end
        missing_prob || rethrow()
        EMPTY_SYMBOLCACHE
    end
    return resolve_named_clocks(provider, history)
end

function create_parameter_timeseries_collection(sswf::SavedSubsystemWithFallback, ps, tspan)
    history = create_parameter_timeseries_collection(sswf.fallback, ps, tspan)
    original = resolve_named_clocks(sswf.fallback, history)
    original === nothing && return nothing
    ss = sswf.saved_subsystem
    templates = ss.timeseries_partition_templates
    (templates === nothing || isempty(templates)) && return original
    function saved_partition(idx, buffer)
        template = get(templates, idx, nothing)
        template === nothing && return buffer
        projected = as_diffeq_array(template, buffer.t)
        # A provider may have already recorded samples at initialization.
        for sample in state_values(buffer)
            push!(projected.u, saved_parameter_values(ss, idx, sample))
        end
        return projected
    end

    ids = collect(eachindex(original))
    buffers = map(id -> saved_partition(id, original[id]), ids)
    newcollection = partition_buffers(parent(original), ids, buffers)
    return ParameterTimeseriesCollection(newcollection, parameter_values(original))
end

function get_saveable_values(sswf::SavedSubsystemWithFallback, ps, tsidx)
    ss = sswf.saved_subsystem
    original = get_saveable_values(sswf.fallback, ps, tsidx)
    ss.identity_partitions === nothing && return original
    tsidx in ss.identity_partitions && return original
    ss.partition_count === nothing && return nothing
    cnt = get(ss.partition_count, tsidx, 0)
    cnt == 0 && return nothing
    return saved_parameter_values(ss, tsidx, original)
end

function saved_parameter_values(ss, tsidx, original)
    toaw = TupleOfArraysWrapper(ss.timeseries_partition_templates[tsidx])
    for idx in ss.indexes_in_partition[tsidx]
        toaw[ss.timeseries_params_map[idx].parameter_idx] = original[idx.parameter_idx]
    end
    return toaw
end

function declares_timeseries(sys, tsidx)
    syms = parameter_symbols_or_nothing(sys)
    # Without symbolic parameters the provider has no buffer it could
    # update under a name of its own, so an unsaved key is dropped.
    syms === nothing && return true
    return any(syms) do sym
        idx = timeseries_parameter_index(sys, sym)
        idx !== nothing && isequal(idx.timeseries_idx, tsidx)
    end
end

function positional_only_update(
        provider, ::Type{P}, ::Type{K}, ::Type{V}
    ) where {P, K <: Integer, V}
    sii_fallback = which(
        with_updated_parameter_timeseries_values, Tuple{Any, Any, Pair}
    )
    sol_fallback = which(
        with_updated_parameter_timeseries_values,
        Tuple{AbstractTimeseriesSolution, Any, Pair}
    )
    cur = provider
    while true
        if cur isa SavedSubsystemWithFallback
            cur = cur.fallback
            continue
        end
        m_sym = which(
            with_updated_parameter_timeseries_values,
            Tuple{typeof(cur), P, Pair{Symbol, V}}
        )
        m_pos = which(
            with_updated_parameter_timeseries_values,
            Tuple{typeof(cur), P, Pair{K, V}}
        )
        if m_sym !== sii_fallback && m_sym !== sol_fallback
            return false
        elseif m_pos !== sii_fallback && m_pos !== sol_fallback
            return true
        end
        if applicable(symbolic_container, cur)
            next = symbolic_container(cur)
            next === cur && return false
            cur = next
        else
            return false
        end
    end
    return
end

function is_symbol_key_error(err, name::Symbol)
    if err isa MethodError
        return err.f === symbolic_container ||
            any(arg -> arg === name || (arg isa Pair && first(arg) === name), err.args)
    elseif err isa ArgumentError
        return occursin("invalid index: :$name", err.msg)
    end
    return false
end

function invoke_named_clock(
        provider, ps, name::Symbol, pos_key::Integer, val, positional::Bool
    )
    if positional
        return with_updated_parameter_timeseries_values(provider, ps, pos_key => val)
    end
    return try
        with_updated_parameter_timeseries_values(provider, ps, name => val)
    catch err
        is_symbol_key_error(err, name) || rethrow()
        with_updated_parameter_timeseries_values(provider, ps, pos_key => val)
    end
end

function isolate_timeseries_vector(sys, ps::Vector, resolved_clock)
    syms = parameter_symbols_or_nothing(sys)
    syms === nothing && return deepcopy(ps)
    work = copy(ps)
    isbitstype(eltype(ps)) && return work
    for sym in syms
        idx = timeseries_parameter_index(sys, sym)
        idx === nothing && continue
        resolved_clock !== nothing && !isequal(idx.timeseries_idx, resolved_clock) && continue
        i = parameter_index(sys, sym)
        i isa Integer || return deepcopy(ps)
        if checkbounds(Bool, work, i) && !isbitstype(typeof(work[i]))
            work[i] = deepcopy(work[i])
        end
    end
    return work
end

function merge_saved_vector_slots(
        sswf::SavedSubsystemWithFallback, ps::Vector, updated::Vector, saved
    )
    ss = sswf.saved_subsystem
    result = ps
    if ss.timeseries_idx_to_param_idx !== nothing
        for (pti, i) in ss.timeseries_idx_to_param_idx
            pti.timeseries_idx in saved || continue
            i isa Integer || return nothing
            isequal(ps[i], updated[i]) && continue
            result === ps && (result = copy(ps))
            result[i] = updated[i]
        end
        return result
    end
    syms = parameter_symbols_or_nothing(sswf.fallback)
    syms === nothing && return nothing
    for sym in syms
        idx = timeseries_parameter_index(sswf.fallback, sym)
        idx === nothing && continue
        idx.timeseries_idx in saved || continue
        i = parameter_index(sswf.fallback, sym)
        i isa Integer || return nothing
        isequal(ps[i], updated[i]) && continue
        result === ps && (result = copy(ps))
        result[i] = updated[i]
    end
    return result
end

# Positional providers accept only the numbers of their clocks, and named
# ones only the names of their buffers.
function update_unplaced_clock(provider, ps, clock::UnplacedClock, val)
    return invoke_named_clock(provider, ps, clock.name, clock.position, val, clock.positional)
end

# An unplaced buffer applies only updates belonging to clocks saved in full.
function update_unplaced_clock(sswf::SavedSubsystemWithFallback, ps, clock::UnplacedClock, val)
    ss = sswf.saved_subsystem
    saved = ss.identity_partitions
    if saved !== nothing && isempty(saved)
        return ps
    end

    resolved_clock = clock.positional ? clock.position : nothing
    work = if ps isa Vector
        isolate_timeseries_vector(sswf.fallback, ps, resolved_clock)
    elseif isbitstype(typeof(ps))
        ps
    else
        deepcopy(ps)
    end
    updated = invoke_named_clock(
        sswf.fallback, work, clock.name, clock.position, val, clock.positional
    )
    saved === nothing && return updated

    # A shallow copy keeps references to unsaved nested arrays intact.
    if ps isa Vector && updated isa typeof(ps)
        merged = merge_saved_vector_slots(sswf, ps, updated, saved)
        merged === nothing || return merged
    end

    syms = parameter_symbols_or_nothing(sswf.fallback)
    syms === nothing && return updated
    changed = eltype(syms)[]
    unsaved_changed = false
    for sym in syms
        idx = timeseries_parameter_index(sswf.fallback, sym)
        idx === nothing && continue
        i = parameter_index(sswf.fallback, sym)
        isequal(parameter_values(ps, i), parameter_values(updated, i)) && continue
        if idx.timeseries_idx in saved
            push!(changed, sym)
        else
            unsaved_changed = true
        end
    end
    unsaved_changed || return updated
    isempty(changed) && return ps
    vals = [parameter_values(updated, parameter_index(sswf.fallback, sym)) for sym in changed]
    return remake_buffer(sswf.fallback, ps, changed, vals)
end

update_discrete(sol, ps, key, val) = with_updated_parameter_timeseries_values(sol, ps, key => val)
function update_discrete(sol, ps, key::NamedOrUnplacedClock, val)
    get_saved_subsystem(sol) === nothing ||
        return with_updated_parameter_timeseries_values(sol, ps, key => val)
    if key isa NamedClock
        return invoke_named_clock(sol, ps, key.name, key.key, val, key.positional)
    end
    return invoke_named_clock(sol, ps, key.name, key.position, val, key.positional)
end

function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        sswf::SavedSubsystemWithFallback, ps, args...
    )
    ss = sswf.saved_subsystem
    if ss.identity_partitions === nothing &&
            !any(arg -> first(arg) isa NamedOrUnplacedClock, args)
        return with_updated_parameter_timeseries_values(sswf.fallback, ps, args...)
    end
    for (tsidx, val) in args
        if tsidx isa UnplacedClock
            ps = update_unplaced_clock(sswf, ps, tsidx, val)
            continue
        end
        if tsidx isa NamedClock
            if ss.identity_partitions === nothing || tsidx.key in ss.identity_partitions
                ps = invoke_named_clock(
                    sswf.fallback, ps, tsidx.name, tsidx.key, val, tsidx.positional
                )
                continue
            end
            cnt = ss.partition_count === nothing ? 0 : get(ss.partition_count, tsidx.key, 0)
            if cnt == 0
                if !declares_timeseries(sswf.fallback, tsidx.key)
                    ps = invoke_named_clock(
                        sswf.fallback, ps, tsidx.name, tsidx.key, val, tsidx.positional
                    )
                end
                continue
            end
            tsidx = tsidx.key
        end
        if ss.identity_partitions === nothing || tsidx in ss.identity_partitions
            ps = with_updated_parameter_timeseries_values(sswf.fallback, ps, tsidx => val)
            continue
        end
        cnt = ss.partition_count === nothing ? 0 : get(ss.partition_count, tsidx, 0)
        if cnt == 0
            # A buffer under a name that is not a declared clock holds the
            # provider's full values and is updated by the provider itself.
            if !declares_timeseries(sswf.fallback, tsidx)
                ps = with_updated_parameter_timeseries_values(sswf.fallback, ps, tsidx => val)
            end
            continue
        end

        # now we know val isa TupleOfArraysWrapper
        for idx in ss.indexes_in_partition[tsidx]
            set_parameter!(
                ps, val[ss.timeseries_params_map[idx].parameter_idx],
                ss.timeseries_idx_to_param_idx[idx]
            )
        end
    end

    return ps
end


function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        sswf::SavedSubsystemWithFallback, params::DespecializedParameters, args...
    )
    updated = with_updated_parameter_timeseries_values(sswf, params.params, args...)
    return DespecializedParameters(updated)
end

"""
    $(TYPEDSIGNATURES)

Translate user-facing `save_idxs` into solver state indexes and subsystem
metadata.

Given a SciML problem `prob` and a possibly symbolic `save_idxs`, return
`(state_save_idxs, saved_subsystem)`. `state_save_idxs` is the integer-only
state selection that should be passed to solver save machinery, while
`saved_subsystem` is the [`SavedSubsystem`](@ref) to pass to `build_solution`.

The helper preserves the scalar/vector shape of the user's request where it
matters: scalar state selections remain scalar, vector state selections remain
vectors, and selections containing only time-series parameters return
`Int[]` for the state portion. Either return value may be `nothing` when no
subset handling is needed.
"""
get_save_idxs_and_saved_subsystem(prob, ::Nothing) = nothing, nothing
function get_save_idxs_and_saved_subsystem(prob, save_idxs::Vector{Int})
    return save_idxs, SavedSubsystem(prob, parameter_values(prob), save_idxs)
end
function get_save_idxs_and_saved_subsystem(prob, save_idx::Int)
    return save_idx, SavedSubsystem(prob, parameter_values(prob), save_idx)
end
function get_save_idxs_and_saved_subsystem(prob, save_idxs)
    if !(save_idxs isa AbstractArray) || symbolic_type(save_idxs) != NotSymbolic()
        _save_idxs = (save_idxs,)
    else
        _save_idxs = save_idxs
    end
    saved_subsystem = SavedSubsystem(prob, parameter_values(prob), _save_idxs)
    if saved_subsystem !== nothing
        _save_idxs = get_saved_state_idxs(saved_subsystem)
        if isempty(_save_idxs)
            # no states to save
            save_idxs = Int[]
        elseif !(save_idxs isa AbstractArray) ||
                symbolic_type(save_idxs) != NotSymbolic()
            # only a single state to save, and save it as a scalar timeseries instead of
            # single-element array
            save_idxs = only(_save_idxs)
        else
            save_idxs = _save_idxs
        end
    else
        # `SavedSubsystem` also returns `nothing` when the selection saves every
        # state variable (and every time-series parameter), in which case
        # symbolic `save_idxs` must still be translated to integer state indexes,
        # preserving the requested order, so raw symbols never leak into integer
        # indexing. Non-symbolic `save_idxs` (e.g. `Colon`) pass through untouched.
        save_idxs = translate_symbolic_save_idxs(prob, save_idxs)
    end

    return save_idxs, saved_subsystem
end

"""
    $(TYPEDSIGNATURES)

Translate symbolic `save_idxs` into integer state indexes, preserving the
requested order and scalarizing symbolic arrays. Non-symbolic `save_idxs` (an
integer, `Colon`, etc.) are returned unchanged. A single symbolic entry that
resolves to one state is returned as a scalar so it is saved as a scalar
timeseries rather than a single-element array.
"""
function translate_symbolic_save_idxs(indp, save_idxs)
    if save_idxs isa AbstractArray && symbolic_type(save_idxs) == NotSymbolic()
        translated = Int[]
        for sym in save_idxs
            _append_state_indices!(translated, indp, sym)
        end
        return translated
    elseif symbolic_type(save_idxs) == NotSymbolic()
        return save_idxs
    else
        translated = Int[]
        _append_state_indices!(translated, indp, save_idxs)
        return length(translated) == 1 ? only(translated) : translated
    end
end

function _append_state_indices!(translated, indp, sym)
    if symbolic_type(sym) == NotSymbolic()
        push!(translated, sym)
    elseif sym isa AbstractArray && is_variable(indp, sym)
        for s in collect(sym)
            push!(translated, variable_index(indp, s))
        end
    else
        idx = variable_index(indp, sym)
        if idx === nothing
            throw(_invalid_save_idxs_symbol_error(indp, sym; allow_timeseries_params = false))
        end
        push!(translated, idx)
    end
    return translated
end

"""
    _invalid_save_idxs_symbol_error(indp, var; allow_timeseries_params = true)

Build the `ArgumentError` for a symbolic entry that cannot be used in
`save_idxs`. Observed quantities get a dedicated message (DifferentialEquations.jl#1036);
other non-state / non-timeseries-parameter symbols keep a generic rejection.
"""
function _invalid_save_idxs_symbol_error(indp, var; allow_timeseries_params::Bool = true)
    if is_observed(indp, var)
        return ArgumentError(
            string(
                "Saving observed variables via `save_idxs` is not yet supported (got $var). ",
                "Observed quantities are computed from the full state and are not stored in `u`, ",
                "so the solver cannot select them with integer state indices. ",
                "Workarounds: (1) omit `save_idxs` and index the full solution with `sol[$var]`; ",
                "(2) use `DiffEqCallbacks.SavingCallback` to record observed values at save times; ",
                "(3) pass the state variables the observed quantity depends on in `save_idxs`. ",
                "See SciML/DifferentialEquations.jl#1036."
            )
        )
    elseif allow_timeseries_params
        return ArgumentError(
            "Can only save variables and timeseries parameters. Got $var."
        )
    else
        return ArgumentError("Can only save variables. Got $var.")
    end
end
