module SciMLBasePythonCallExt

using PythonCall: PythonCall, Py, PyList, pyimport, pyconvert, pyisinstance, pybuiltins,
    pydict, pyexec
using SciMLBase: SciMLBase, AbstractODESolution
using SymbolicIndexingInterface: symbolic_type, NotSymbolic

const SolutionWrapperTypes = @NamedTuple{array::Py, vector::Py}
const solution_wrapper_types = Ref{SolutionWrapperTypes}()

function _is_symbolic_index(idx)
    symbolic_type(idx) != NotSymbolic() && return true
    idx isa Union{Tuple, AbstractArray} || return false
    return symbolic_type(eltype(idx)) != NotSymbolic() ||
        any(x -> symbolic_type(x) != NotSymbolic(), idx)
end

function __init__()
    solution_wrapper_types[] = pyexec(
        SolutionWrapperTypes,
        """
        from copy import copy as _copy
        from juliacall import AnyValue, ArrayValue, ValueBase, VectorValue

        def solution_wrapper(base):
            class SolutionValue(base):
                __slots__ = ()

                def __getitem__(self, key):
                    first = key
                    if issubclass(type(key), tuple) and tuple.__len__(key):
                        first = tuple.__getitem__(key, 0)
                    if issubclass(type(first), (ValueBase, tuple, list)) and _is_symbolic_index(first):
                        # Julia's symbolic indexing uses the original indices, including the time index.
                        return AnyValue.__getitem__(self, key)
                    return base.__getitem__(self, key)

                def __copy__(self):
                    # Let the standard wrapper copy the Julia solution before rewrapping it.
                    return _wrap_solution(_copy(_wrap_solution(base, self)))

                def __reduce__(self):
                    # Store a standard JuliaCall wrapper and rewrap it when unpickling.
                    return _wrap_solution, (_wrap_solution(base, self),)

            return SolutionValue

        array = solution_wrapper(ArrayValue)
        vector = solution_wrapper(VectorValue)
        """,
        pydict((; _is_symbolic_index, _wrap_solution = PythonCall.pyjl))
    )
    return nothing
end

PythonCall.pyjltype(::AbstractODESolution) = solution_wrapper_types[].array
PythonCall.pyjltype(::AbstractODESolution{T, 1}) where {T} = solution_wrapper_types[].vector

# SciML uses a function's arity (number of arguments) to determine if it operates in place.
# PythonCall does not preserve arity, so we inspect Python functions to find their arity.
function SciMLBase.numargs(f::Py)
    inspect = pyimport("inspect")
    f2 = hasproperty(f, :py_func) ? f.py_func : f
    # if `f` is a bound method (i.e., `self.f`), `getfullargspec` includes
    # `self` in the `args` list. So, we subtract 1 in that case:
    return pyconvert(Int, length(first(inspect.getfullargspec(f2))) - inspect.ismethod(f2))
end

function _pyconvert(x::Py)
    return pyisinstance(x, pybuiltins.list) ? _promoting_collect(_pyconvert(x) for x in x) :
        pyconvert(Any, x)
end
_pyconvert(x::PyList) = _promoting_collect(_pyconvert(x) for x in x)
_pyconvert(x) = x

# _promoting_collect might copy its input
_promoting_collect(x) = _promoting_collect(collect(x))
function _promoting_collect(x::AbstractArray)
    isconcretetype(eltype(x)) && return x
    T = mapreduce(typeof, promote_type, x)
    return T == eltype(x) ? x : T.(x)
end

SciMLBase.prepare_initial_state(u0::Union{Py, PyList}) = _pyconvert(u0)
SciMLBase.prepare_function(f::Py) = _pyconvert ∘ f

end
