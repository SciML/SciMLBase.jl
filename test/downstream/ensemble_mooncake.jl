using Test, SciMLBase
using Mooncake: Mooncake

@testset "Mooncake map with mixed float precisions" begin
    x = Union{Float32, Float64}[1.0f0, 1.0 + 2.0^-35]
    for mapper in (SciMLBase.responsible_map, SciMLBase.tmap)
        @testset "$(nameof(mapper))" begin
            expected = mapper(identity, x)
            x_dual = Mooncake.zero_fcodual(x)
            y_dual, pullback = Mooncake.rrule!!(
                Mooncake.zero_fcodual(mapper), Mooncake.zero_fcodual(identity), x_dual
            )
            actual = Mooncake.primal(y_dual)
            @test typeof(actual) === typeof(expected)
            @test all(actual[i] === x[i] for i in eachindex(x))

            seed = Union{Float32, Float64}[2.0f0, 3.0 + 2.0^-35]
            Mooncake.tangent(y_dual) .= seed
            pullback(Mooncake.NoRData())
            dx = Mooncake.tangent(x_dual)
            @test all(dx[i] === seed[i] for i in eachindex(x))
        end
    end
end

@testset "Mooncake map widening matches the plain mappers" begin
    inputs = (
        Union{Missing, Float64}[1.0, missing, 2.0],
        Real[1.0f0, 2.0, 3],
        Any[1.5, Int64(2)^53 + 1, missing, nothing],
    )
    for mapper in (SciMLBase.responsible_map, SciMLBase.tmap), x in inputs
        expected = mapper(identity, x)
        y_dual, _ = Mooncake.rrule!!(
            Mooncake.zero_fcodual(mapper), Mooncake.zero_fcodual(identity),
            Mooncake.zero_fcodual(x)
        )
        actual = Mooncake.primal(y_dual)
        @test typeof(actual) === typeof(expected) === typeof(map(identity, x))
        @test all(actual[i] === x[i] for i in eachindex(x))
    end
end

@testset "Mooncake map pullbacks" begin
    for mapper in (SciMLBase.responsible_map, SciMLBase.tmap)
        @testset "$(nameof(mapper))" begin
            @testset "Aliased results" begin
                x = [5.0]
                x_dual = Mooncake.zero_fcodual([x, x])
                y_dual, pullback = Mooncake.rrule!!(
                    Mooncake.zero_fcodual(mapper), Mooncake.zero_fcodual(identity), x_dual
                )
                @test sum(sum, Mooncake.primal(y_dual)) == 10.0
                for dy in Mooncake.tangent(y_dual)
                    dy[1] += 1.0
                end
                pullback(Mooncake.NoRData())
                dx = Mooncake.tangent(x_dual)
                @test dx[1] === dx[2]
                @test dx[1] == [2.0]
            end

            @testset "Mixed precision gradient" begin
                loss(mapper, x) = sum(Float64, mapper(identity, x))
                x = Union{Float32, Float64}[1.0f0, 1.0 + 2.0^-35]
                cache = Mooncake.prepare_gradient_cache(loss, mapper, x)
                value, (_, _, dx) = Mooncake.value_and_gradient!!(cache, loss, mapper, x)
                @test value === 2.0 + 2.0^-35
                @test dx[1] === 1.0f0
                @test dx[2] === 1.0
            end

            @testset "Captured scalar gradient" begin
                loss(mapper, a) = sum(mapper(x -> a * x, [2.0, 3.0]))
                cache = Mooncake.prepare_gradient_cache(loss, mapper, 4.0)
                value, (_, _, da) = Mooncake.value_and_gradient!!(cache, loss, mapper, 4.0)
                @test value === 20.0
                @test da === 5.0
            end
        end
    end
end
