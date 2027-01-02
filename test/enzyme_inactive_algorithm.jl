using SciMLBase
using Enzyme
using Test

import Enzyme: EnzymeRules

# Regression test for SciMLSensitivity.jl#1499.
#
# Solver algorithms are pure configuration and are never differentiated with
# respect to, so the whole `AbstractDEAlgorithm` hierarchy must be declared
# `EnzymeRules.inactive_type`. Without this, on Julia 1.12+ a nested
# polyalgorithm (e.g. the `CompositeAlgorithm` behind `DefaultODEAlgorithm`)
# gets split by the "inline-roots" calling convention and trips Enzyme's
# `roots_activep != activep` assertion inside the `solve_up` custom rule.
struct Issue1499ODEAlg <: SciMLBase.AbstractODEAlgorithm end
struct Issue1499SDEAlg <: SciMLBase.AbstractSDEAlgorithm end
struct Issue1499DAEAlg <: SciMLBase.AbstractDAEAlgorithm end

@testset "AbstractDEAlgorithm is Enzyme-inactive (SciMLSensitivity#1499)" begin
    @test EnzymeRules.inactive_type(Issue1499ODEAlg)
    @test EnzymeRules.inactive_type(Issue1499SDEAlg)
    @test EnzymeRules.inactive_type(Issue1499DAEAlg)
    @test EnzymeRules.inactive_type(SciMLBase.AbstractDEAlgorithm)
end

if isdefined(Base, :ispublic)
    @testset "Sensitivity algorithm supertypes are public" begin
        for name in (
                :AbstractSensitivityAlgorithm,
                :AbstractOverloadingSensitivityAlgorithm,
                :AbstractForwardSensitivityAlgorithm,
                :AbstractAdjointSensitivityAlgorithm,
                :AbstractSecondOrderSensitivityAlgorithm,
                :AbstractShadowingSensitivityAlgorithm,
            )
            @test Base.ispublic(SciMLBase, name)
        end
    end
end

@testset "Enzyme reverse mode through `u` of a solution of unknown type" begin
    build = Ref{Any}(SciMLBase.build_linear_solution)
    loss(b) = sum(build[](nothing, 2 .* b, nothing, nothing).u)
    db = zeros(2)
    Enzyme.autodiff(Reverse, Const(loss), Active, Duplicated([1.0, 2.0], db))
    @test db == [2.0, 2.0]
end

@testset "Diagnostic and keyword validation hooks are Enzyme-inactive" begin
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(SciMLBase.check_error), Any})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(SciMLBase.report_integrator_failure), Any, Val{:dt_NaN}})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(SciMLBase.checkkwargs), Any})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(Core.kwcall), NamedTuple{(:abstol,), Tuple{Float64}}, typeof(SciMLBase.checkkwargs), Any})
    @test EnzymeRules.is_inactive_from_sig(Tuple{typeof(SciMLBase.warn_controller_kwargs), Any})
end

@testset "ODEProblem inference when isinplace is runtime-determined" begin
    f_oop(u, p, t) = p .* u
    # Passing `f` through a Ref prevents constant folding of `isinplace(f, 4)`.
    build_prob(f_ref, u0, p) = ODEProblem(f_ref[], u0, (0.0, 1.0), p)
    rt = Core.Compiler.return_type(
        build_prob, Tuple{Base.RefValue{typeof(f_oop)}, Vector{Float64}, Vector{Float64}}
    )
    @test rt !== Any
    @test rt <: ODEProblem
end
