module SciMLBaseJLArraysExt

using JLArrays: JLArray
import SciMLBase: _checkinit_materialize_host

# JLArrays storage is host memory, so `Array(x)` (memcpy) reads values without
# launching a kernel, while `any`/`map`/broadcast/norm on a device residual
# would. Opt device residuals and diagonals in to the bulk host copy in the
# CheckInit mask/norm. Other device backends keep the native kernel path.
_checkinit_materialize_host(::Type{<:JLArray}) = true
_checkinit_materialize_host(::Type{<:SubArray{<:Any, <:Any, <:JLArray}}) = true

end
