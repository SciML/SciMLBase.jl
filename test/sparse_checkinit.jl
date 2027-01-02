using Test, SciMLBase, JLArrays, LinearAlgebra
import ArrayInterface
import SparseArrays
import Tracker

# A sparse wrapper whose values support bulk transfer only. Accessing a
# scalar would fail on a GPU with scalar indexing disabled.
struct DeviceValues <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(v::DeviceValues) = size(v.data)
ArrayInterface.fast_scalar_indexing(::Type{DeviceValues}) = false

struct DeviceMass <: SparseArrays.AbstractSparseMatrix{Float64, Int}
    data::SparseArrays.SparseMatrixCSC{Float64, Int}
end
Base.size(m::DeviceMass) = size(m.data)
Base.getindex(::DeviceMass, ::Int, ::Int) = error("scalar indexing")
SparseArrays.nonzeros(m::DeviceMass) = DeviceValues(SparseArrays.nonzeros(m.data))
SparseArrays.SparseMatrixCSC(m::DeviceMass) = copy(m.data)

struct CheckIntegrator <: SciMLBase.DEIntegrator{Nothing, false, Vector{Float64}, Float64}
    u::Vector{Float64}
    p::Nothing
    t::Float64
    opts::NamedTuple{()}
end

struct CheckIntegratorNorm{U, D, O} <: SciMLBase.DEIntegrator{Nothing, false, U, Float64}
    u::U
    p::Nothing
    t::Float64
    opts::O
    du::D
end

# A bulk-transfer-only backend: `Array(x)` (memcpy) reads the values, while
# scalar indexing and native reduction are unavailable. It opts in to the
# CheckInit bulk host copy by extending the hook, as the JLArrays extension
# does for `JLArray`.
struct BulkOnly <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(b::BulkOnly) = size(b.data)
Base.getindex(::BulkOnly, ::Int) = error("scalar indexing disabled")
Base.Array(b::BulkOnly) = copy(b.data)
LinearAlgebra.norm(::BulkOnly) = error("native reduction disabled")
SciMLBase._checkinit_materialize_host(::Type{BulkOnly}) = true

# A slow-indexing residual that only broadcasts with a mask on its own backend.
struct NativeOnly{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(x::NativeOnly) = size(x.data)
Base.getindex(x::NativeOnly, i::Int) = x.data[i]
Base.setindex!(x::NativeOnly, value, i::Int) = (x.data[i] = value; x)
ArrayInterface.fast_scalar_indexing(::Type{<:NativeOnly}) = false
Base.similar(x::NativeOnly, ::Type{T}) where {T} = NativeOnly{T}(similar(x.data, T))
Base.similar(x::NativeOnly, ::Type{T}, dims::Dims) where {T} = NativeOnly{T}(similar(x.data, T, dims))
Base.copyto!(x::NativeOnly, source::AbstractVector) = (copyto!(x.data, source); x)
Base.Broadcast.broadcasted(::typeof(*), mask::Vector{Bool}, x::NativeOnly) =
    error("native broadcast rejects host arrays")
Base.Broadcast.broadcasted(::typeof(*), mask::NativeOnly{Bool}, x::NativeOnly) =
    NativeOnly(mask.data .* x.data)
Base.Broadcast.broadcasted(::typeof(/), x::NativeOnly, tolerance::NativeOnly) =
    NativeOnly(x.data ./ tolerance.data)
Base.copy(x::NativeOnly) = NativeOnly(copy(x.data))

@testset "CheckInit with sparse and diagonal mass matrices" begin
    u0 = [1.0, 1.0]
    integrator = CheckIntegrator(u0, nothing, 0.0, (;))
    function check(M, residual)
        f = ODEFunction{false}((u, p, t) -> residual; mass_matrix = M)
        prob = ODEProblem(f, u0, (0.0, 1.0))
        return SciMLBase.get_initial_values(
            prob, integrator, f, SciMLBase.CheckInit(), Val(false); abstol = 1.0e-8
        )
    end
    for wrap in (identity, DeviceMass)
        # Explicit zeros in the second row and column leave u₂ algebraic.
        M = wrap(SparseArrays.sparse([1, 1, 2], [1, 2, 1], [1.0, 0.0, 0.0], 2, 2))
        @test check(M, [5.0, 0.0]) == (u0, nothing, true)
        @test_throws SciMLBase.CheckInitFailureError check(M, [5.0, 1.0])
        @test check(wrap(SparseArrays.spdiagm(ones(2))), [5.0, 1.0]) == (u0, nothing, true)
    end
    for device in (identity, jl)
        # The mask of a sparse host diagonal must also reach a device residual.
        for d in (device([1.0, 0.0]), SparseArrays.sparsevec([1], [1.0], 2))
            M = Diagonal(d)
            @test check(M, device([5.0, 0.0])) == (u0, nothing, true)
            @test_throws SciMLBase.CheckInitFailureError check(M, device([5.0, 1.0]))
        end
        @test check(Diagonal(device([2.0, 3.0])), device([5.0, 1.0])) == (u0, nothing, true)
    end
end

@testset "CheckInit preserves device residual shape" begin
    u0 = [1.0, 1.0]
    # Maximum absolute column mean: on a flattened residual this reports 0.2,
    # on the shaped 2x2 residual `jl(Float32[.8 9; 7 0])` it reports 0.4.
    colmean(x, t) = maximum(sum(abs, Array(x); dims = 1)) / size(x, 1)
    integ = CheckIntegratorNorm(u0, nothing, 0.0, (internalnorm = colmean,), [0.0, 0.0])
    function check(M, residual; abstol)
        f = ODEFunction{false}((u, p, t) -> residual; mass_matrix = M)
        prob = ODEProblem(f, u0, (0.0, 1.0))
        return SciMLBase.get_initial_values(
            prob, integ, f, SciMLBase.CheckInit(), Val(false); abstol = abstol
        )
    end
    M = Diagonal(jl(Float32[0, 1, 1, 0]))
    @test_throws SciMLBase.CheckInitFailureError check(
        M, jl(Float32[0.8 9; 7 0]); abstol = 0.3f0
    )
    @test check(M, jl(Float32[0.8 9; 7 0]); abstol = 0.5f0) == (u0, nothing, true)
    # A 2x2 tolerance only broadcasts against the shaped residual.
    @test check(M, jl(Float32[0 0; 0 0]); abstol = jl(Float32[1 1; 1 1])) ==
        (u0, nothing, true)
    @test_throws SciMLBase.CheckInitFailureError check(
        M, jl(Float32[0.8 9; 7 0]); abstol = jl(Float32[0.05 0.05; 0.05 0.05])
    )
    # The default norm with a matrix tolerance is shaped as well.
    integ_default = CheckIntegratorNorm(u0, nothing, 0.0, NamedTuple(), [0.0, 0.0])
    function check_default(residual; abstol)
        f = ODEFunction{false}((u, p, t) -> residual; mass_matrix = M)
        prob = ODEProblem(f, u0, (0.0, 1.0))
        return SciMLBase.get_initial_values(
            prob, integ_default, f, SciMLBase.CheckInit(), Val(false); abstol = abstol
        )
    end
    @test check_default(jl(Float32[0 0; 0 0]); abstol = jl(Float32[1 1; 1 1])) ==
        (u0, nothing, true)
    @test_throws SciMLBase.CheckInitFailureError check_default(
        jl(Float32[0.8 9; 7 0]); abstol = jl(Float32[0.05 0.05; 0.05 0.05])
    )
end

@testset "CheckInit dispatches device internalnorm" begin
    u0 = [1.0, 1.0]
    # A norm that only accepts the device residual: receiving a host copy
    # would throw `MethodError`. The bulk copy inside keeps it kernel-free.
    jl_norm(x::JLArrays.JLArray, t) = norm(Array(x))
    integ = CheckIntegratorNorm(u0, nothing, 0.0, (internalnorm = jl_norm,), [0.0, 0.0])
    M = Diagonal(jl([1.0, 0.0]))
    function check_ode(residual; abstol)
        f = ODEFunction{false}((u, p, t) -> residual; mass_matrix = M)
        prob = ODEProblem(f, u0, (0.0, 1.0))
        return SciMLBase.get_initial_values(
            prob, integ, f, SciMLBase.CheckInit(), Val(false); abstol = abstol
        )
    end
    @test check_ode(jl([5.0, 0.0]); abstol = 10.0) == (u0, nothing, true)
    @test_throws SciMLBase.CheckInitFailureError check_ode(
        jl([5.0, 1.0]); abstol = 1.0e-8
    )
    @test check_ode(jl([0.0, 0.5]); abstol = jl([1.0, 1.0])) == (u0, nothing, true)
    @test_throws SciMLBase.CheckInitFailureError check_ode(
        jl([0.0, 2.0]); abstol = jl([1.0, 1.0])
    )
    function check_dae(residual; abstol)
        f = DAEFunction{false}((du, u, p, t) -> residual)
        prob = DAEProblem(f, [1.0, 1.0], u0, (0.0, 1.0), 1.0)
        return SciMLBase.get_initial_values(
            prob, integ, f, SciMLBase.CheckInit(), Val(false); abstol = abstol
        )
    end
    @test check_dae(jl([5.0, 0.0]); abstol = 10.0) == (u0, nothing, true)
    @test_throws SciMLBase.CheckInitFailureError check_dae(
        jl([5.0, 1.0]); abstol = 1.0e-8
    )
    @test check_dae(jl([0.5, 0.5]); abstol = jl([1.0, 1.0])) == (u0, nothing, true)
    @test_throws SciMLBase.CheckInitFailureError check_dae(
        jl([2.0, 0.0]); abstol = jl([1.0, 1.0])
    )
end

@testset "CheckInit with rank-zero device tolerances" begin
    u0 = jl(fill(0.25))
    du0 = jl(fill(0.0))
    calls = Union{Float64, typeof(u0)}[]
    function record_norm(x::Float64, t)
        push!(calls, x)
        return abs(x)
    end
    function record_norm(x::JLArrays.JLArray{Float64, 0}, t)
        push!(calls, x)
        return norm(Array(x))
    end
    integrator = CheckIntegratorNorm(u0, nothing, 0.0, (internalnorm = record_norm,), du0)
    f = DAEFunction{false}((du, u, p, t) -> u)
    prob = DAEProblem(f, du0, u0, (0.0, 1.0))
    function check(abstol)
        return SciMLBase.get_initial_values(
            prob, integrator, f, SciMLBase.CheckInit(), Val(false); abstol = abstol
        )
    end
    @test check(jl(fill(1.0))) === (u0, nothing, true)
    @test Tuple(calls) === (0.25,)

    empty!(calls)
    @test_throws SciMLBase.CheckInitFailureError check(jl(fill(0.125)))
    @test Tuple(calls) === (2.0, u0)

    empty!(calls)
    @test check(1.0) === (u0, nothing, true)
    @test Tuple(calls) === (u0,)
end

@testset "CheckInit keeps Tracker residuals differentiable" begin
    function run(x)
        f = DAEFunction{false}((du, u, p, t) -> u)
        prob = DAEProblem(f, x, [3.0, 4.0], (0.0, 1.0), 1.0)
        integ = CheckIntegratorNorm(x, nothing, 0.0, NamedTuple(), [0.0, 0.0])
        return SciMLBase.get_initial_values(
            prob, integ, f, SciMLBase.CheckInit(), Val(false); abstol = 10.0
        )
    end
    # The residual norm is 5, below tolerance; differentiating the accepted
    # check must reach the native norm and yield the gradient of `sum(x .^ 2)`.
    @test only(Tracker.gradient(x -> (run(x); sum(x .^ 2)), [3.0, 4.0])) ≈ [6.0, 8.0]
end

@testset "CheckInit bulk host copy for opted-in residuals" begin
    u0 = [1.0, 1.0]
    integrator = CheckIntegrator(u0, nothing, 0.0, (;))
    function check(M, residual)
        f = ODEFunction{false}((u, p, t) -> residual; mass_matrix = M)
        prob = ODEProblem(f, u0, (0.0, 1.0))
        return SciMLBase.get_initial_values(
            prob, integrator, f, SciMLBase.CheckInit(), Val(false); abstol = 0.5
        )
    end
    # `BulkOnly` errors on scalar indexing and native `norm`, so only the
    # bulk host copy can check it: 0.25 accepts, 1.0 rejects.
    M = Diagonal(BulkOnly([1.0, 0.0]))
    @test check(M, BulkOnly([5.0, 0.25])) == (u0, nothing, true)
    @test_throws SciMLBase.CheckInitFailureError check(M, BulkOnly([5.0, 1.0]))
    integ = CheckIntegratorNorm(u0, nothing, 0.0, NamedTuple(), [0.0, 0.0])
    function check_dae(residual)
        f = DAEFunction{false}((du, u, p, t) -> residual)
        prob = DAEProblem(f, [1.0, 1.0], u0, (0.0, 1.0), 1.0)
        return SciMLBase.get_initial_values(
            prob, integ, f, SciMLBase.CheckInit(), Val(false); abstol = 0.5
        )
    end
    @test check_dae(BulkOnly([0.25, 0.0])) == (u0, nothing, true)
    @test_throws SciMLBase.CheckInitFailureError check_dae(BulkOnly([1.0, 0.0]))
end

@testset "CheckInit preserves the native mask for slow residuals" begin
    u0 = [1.0, 1.0]
    integrator = CheckIntegrator(u0, nothing, 0.0, (;))
    function check(residual; abstol)
        f = ODEFunction{false}((u, p, t) -> residual; mass_matrix = Diagonal([1.0, 0.0]))
        prob = ODEProblem(f, u0, (0.0, 1.0))
        return SciMLBase.get_initial_values(
            prob, integrator, f, SciMLBase.CheckInit(), Val(false); abstol = abstol
        )
    end
    for tolerance in (0.5, NativeOnly([0.5, 0.5]))
        @test check(NativeOnly([5.0, 0.25]); abstol = tolerance) == (u0, nothing, true)
        @test_throws SciMLBase.CheckInitFailureError check(
            NativeOnly([5.0, 1.0]); abstol = tolerance
        )
    end
end
