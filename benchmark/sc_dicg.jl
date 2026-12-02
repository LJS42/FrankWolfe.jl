using FrankWolfe
using Printf
using Random
using Statistics

function benchmark_case(x0, target, weights, quartic; repetitions=5)
    function f(x)
        return sum(eachindex(x, target, weights)) do i
            z = abs2(x[i] - target[i])
            return weights[i] * z * (0.5 + quartic * z / 4)
        end
    end
    function grad!(g, x)
        @. g = weights * (x - target) * (1 + quartic * (x - target)^2)
        return g
    end

    lmo = FrankWolfe.ZeroOneHypercubeLMO()
    function solve(memory)
        stats = FrankWolfe.SCDICGStats()
        result = secant_conjugate_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo,
            x0;
            memory,
            stats,
            safeguard=true,
            epsilon=1e-7,
            max_iteration=10_000,
            line_search=FrankWolfe.Secant(),
        )
        return result, stats
    end

    solve(1)
    solve(2)
    runs = [@timed(solve(memory)) for memory in (1, 2), _ in 1:repetitions]
    return map(eachrow(runs)) do samples
        result, stats = first(samples).value
        return (
            result=result,
            stats=stats,
            seconds=median(run.time for run in samples),
            bytes=median(run.bytes for run in samples),
            allocations=median(Base.gc_alloc_count(run.gcstats) for run in samples),
        )
    end
end

function main()
    rng = MersenneTwister(42)
    n = 18
    x0 = 0.25 .+ 0.5 .* rand(rng, n)
    interior = 0.15 .+ 0.7 .* rand(rng, n)
    boundary = copy(interior)
    boundary[1:3:end] .= -0.15
    boundary[2:3:end] .= 1.15

    println(
        "objective,solution,weight_ratio,memory,status,ms,iterations,objective_value,fw_gap,single,double,truncated,lmo_calls,bytes,allocations",
    )
    for (form, quartic) in (("quadratic", 0.0), ("quartic", 2.0)),
        (solution, target) in (("interior", interior), ("boundary", boundary)),
        ratio in (10, 10_000)

        weights = 10 .^ range(0, log10(ratio); length=n)
        for (memory, trial) in enumerate(benchmark_case(x0, target, weights, quartic))
            result, stats = trial.result, trial.stats
            @printf(
                "%s,%s,%d,%d,%s,%.3f,%d,%.8e,%.8e,%d,%d,%d,%d,%d,%d\n",
                form,
                solution,
                ratio,
                memory,
                result.status,
                1000 * trial.seconds,
                stats.iterations,
                result.primal,
                result.dual_gap,
                stats.single_corrections,
                stats.double_corrections,
                stats.truncated_steps,
                stats.lmo_calls,
                Int(trial.bytes),
                Int(trial.allocations),
            )
        end
    end
    return nothing
end

main()
