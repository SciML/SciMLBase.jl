using Test, SciMLBase, JLArrays, LinearAlgebra
import ArrayInterface
import SparseArrays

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
        for d in ([1.0, 1.0], [2.0, 3.0])
            @test check(Diagonal(device(d)), device([5.0, 1.0])) == (u0, nothing, true)
        end
    end
end
