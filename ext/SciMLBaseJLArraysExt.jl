module SciMLBaseJLArraysExt

using JLArrays: JLArray
import SciMLBase: _checkinit_materialize_host

_checkinit_materialize_host(::Type{<:JLArray}) = true
_checkinit_materialize_host(::Type{<:SubArray{<:Any, <:Any, <:JLArray}}) = true

end
