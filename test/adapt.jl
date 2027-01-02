using Adapt, SciMLBase, Test

f(u, p) = u .* u .- p
u0 = [1.0f0, 1.0f0]

for iip in (true, false)
    prob = SciMLBase.ImmutableNonlinearProblem{iip}(f, u0, 2.0f0)
    adapted = Adapt.adapt(nothing, prob)
    @test typeof(prob) === typeof(adapted)
    @test SciMLBase.isinplace(adapted) === iip
end

splatted(; kwargs...) = values(kwargs)
resplat(kwargs) = splatted(; kwargs...)

@testset "ImmutableNonlinearProblem keywords stay isbits" begin
    ff = SciMLBase.NonlinearFunction{false, SciMLBase.FullSpecialize}((u, p) -> u)
    build() = SciMLBase.ImmutableNonlinearProblem{false}(
        ff, 1.0, nothing; abstol = 1.0e-8, maxiters = 5
    )
    prob = @inferred build()
    @test isbitstype(typeof(prob))

    # `kwargs` must keep behaving like an ordinary keyword splat
    nt = (; abstol = 1.0e-8, maxiters = 5)
    kw = prob.kwargs
    @test kw isa Base.Pairs
    @test kw == pairs(nt)
    if isbits(pairs(nt))
        # Loading SciMLBase should not invalidate Base's native keyword-pair lookup.
        @test all(m -> m.module !== SciMLBase, methods(keys, Tuple{Base.Pairs{Symbol}}))
    end
    @test length(kw) == 2
    @test axes(kw) == axes(pairs(nt))
    @test keys(kw) == (:abstol, :maxiters)
    @test keys(kw)[2] === :maxiters
    @test values(kw) === nt
    @test collect(kw) == [:abstol => 1.0e-8, :maxiters => 5]
    @test collect(Iterators.reverse(kw)) == [:maxiters => 5, :abstol => 1.0e-8]
    @test last(kw) == (:maxiters => 5)
    @test haskey(kw, :abstol)
    @test !haskey(kw, :reltol)
    @test kw[:maxiters] === 5
    @test get(kw, :reltol, 2) === 2
    @test Dict(kw) == Dict(pairs(nt))
    @test @inferred(resplat(kw)) === nt
    @test @inferred(merge((;), kw)) === nt

    for other in (
            remake(prob),
            remake(prob; u0 = 2.0),
            Adapt.adapt(nothing, prob),
            convert(
                SciMLBase.ImmutableNonlinearProblem,
                NonlinearProblem(ff, 1.0, nothing; nt...)
            ),
        )
        @test isbitstype(typeof(other))
        @test values(other.kwargs) === nt
    end

    updated = remake(prob; abstol = 1.0e-4)
    @test isbitstype(typeof(updated))
    @test values(updated.kwargs) === (; abstol = 1.0e-4, maxiters = 5)
    replaced = remake(prob; kwargs = (; reltol = 1.0e-3))
    @test isbitstype(typeof(replaced))
    @test values(replaced.kwargs) === (; reltol = 1.0e-3)
end
