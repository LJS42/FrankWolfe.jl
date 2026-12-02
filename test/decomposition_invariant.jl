module Test_decomposition_invariant

using FrankWolfe
using Test
using LinearAlgebra
using Random
using SparseArrays
using GLPK
import MathOptInterface
using StableRNGs

const MOI = MathOptInterface
const MOIU = MOI.Utilities

rng = StableRNG(42)
Random.seed!(StableRNG(42), 42)

o = GLPK.Optimizer()
MOI.set(o, MOI.Silent(), true)
MOI.empty!(o)

@testset "Hypercube interface" begin
    # no fixed variable
    cube = FrankWolfe.ZeroOneHypercubeLMO()
    n = 5
    cube_MOI = FrankWolfe.convert_mathopt(cube, o; dimension=n)
    x = fill(0.4, n)
    d = 10 * randn(rng, n)
    gamma_max = FrankWolfe.dicg_maximum_step(cube, d, x)
    gamma_max_MOI = FrankWolfe.dicg_maximum_step(cube_MOI, d, x)
    @test gamma_max > 0
    @test gamma_max_MOI > 0
    # point in the interior => inface away == -v_fw
    v = FrankWolfe.compute_extreme_point(cube, d)
    a = FrankWolfe.compute_inface_extreme_point(cube, d, x)
    a_MOI = FrankWolfe.compute_inface_extreme_point(cube_MOI, d, x)
    @test v == a
    @test v == a_MOI

    # using the maximum step size sets at least one coordinate to 0
    x2 = x - gamma_max * d
    x2_MOI = x - gamma_max_MOI * d
    @test count(xi -> abs(xi * (1 - xi)) ≤ 1e-10, x2) ≥ 1
    @test count(xi -> abs(xi * (1 - xi)) ≤ 1e-10, x2_MOI) ≥ 1
    # one variable fixed to zero
    x_fixed = copy(x)
    x_fixed[3] = 0
    # positive entry in the direction, gamma_max = 0
    d2 = randn(rng, n)
    d2[3] = 1
    gamma_max2 = FrankWolfe.dicg_maximum_step(cube, d2, x_fixed)
    gamma_max2_MOI = FrankWolfe.dicg_maximum_step(cube_MOI, d2, x_fixed)
    @test gamma_max2 == 0
    @test gamma_max2_MOI == 0
    # with a zero direction on the fixed coordinate, positive steps are allowed
    d2[3] = 0
    @test FrankWolfe.dicg_maximum_step(cube, d2, x) > eps()
    @test FrankWolfe.dicg_maximum_step(cube_MOI, d2, x) > eps()
    # fixing a variable to one unfixes it from zero
    x_fixed[3] = 1
    d2[3] = -1
    gamma_max3 = FrankWolfe.dicg_maximum_step(cube, d2, x_fixed)
    gamma_max3_MOI = FrankWolfe.dicg_maximum_step(cube_MOI, d2, x_fixed)
    @test gamma_max3 == 0
    @test gamma_max3_MOI == 0
end

@testset "Simplex interfaces" begin
    @testset "Unit simplex" begin
        lmo = FrankWolfe.UnitSimplexLMO(4.0)
        n = 5
        lmo_MOI = FrankWolfe.convert_mathopt(lmo, o; dimension=n)
        # x interior
        x = fill(0.4, n)
        d = 10 * randn(rng, n)
        gamma_max = FrankWolfe.dicg_maximum_step(lmo, d, x)
        gamma_max_MOI = FrankWolfe.dicg_maximum_step(lmo_MOI, d, x)
        @test gamma_max > 0
        @test gamma_max_MOI > 0
        x2 = x - gamma_max * d
        x2_MOI = x - gamma_max_MOI * d
        @test sum(x2) <= lmo.right_side + 100 * eps()
        @test sum(x2_MOI) <= lmo.right_side + 100 * eps()
        @test count(<=(eps()), x2) >= 1 || sum(x2) ≈ lmo.right_side
        @test count(<=(1e-4), x2_MOI) >= 1 || sum(x2_MOI) ≈ lmo.right_side
        x_fixed = copy(x)
        x_fixed[3] = 0
        # positive entry in the direction, gamma_max = 0
        d2 = randn(rng, n)
        d2[3] = 1
        gamma_max2 = FrankWolfe.dicg_maximum_step(lmo, d2, x_fixed)
        gamma_max2_MOI = FrankWolfe.dicg_maximum_step(lmo_MOI, d2, x_fixed)
        @test gamma_max2 == 0
        @test gamma_max2_MOI == 0
        # only improving direction is fixed to its face -> best vector is zero
        d3 = ones(n)
        d3[3] = -1
        @test FrankWolfe.compute_inface_extreme_point(lmo, d3, x_fixed) == zeros(n)
        @test FrankWolfe.compute_inface_extreme_point(lmo, SparseArrays.sparse(d3), x_fixed) ==
              zeros(n)

        @test FrankWolfe.compute_inface_extreme_point(lmo_MOI, d3, x_fixed) == zeros(n)
        @test FrankWolfe.compute_inface_extreme_point(lmo_MOI, SparseArrays.sparse(d3), x_fixed) ==
              zeros(n)

        # the single in-face point if iterate is zero is zero
        @test FrankWolfe.compute_inface_extreme_point(lmo, randn(rng, n), zeros(n)) == zeros(n)
        @test FrankWolfe.compute_inface_extreme_point(lmo_MOI, randn(rng, n), zeros(n)) == zeros(n)

        # fix iterate on the simplex face
        x_fixed[4] += lmo.right_side - sum(x_fixed)
        @test all(>=(0), x_fixed)
        @test sum(x_fixed) ≈ lmo.right_side

        # away point remains on the simplex face
        @test norm(FrankWolfe.compute_inface_extreme_point(lmo, -ones(n), x_fixed)) ==
              lmo.right_side
        @test norm(FrankWolfe.compute_inface_extreme_point(lmo, ones(n), x_fixed)) == lmo.right_side
        @test norm(
            FrankWolfe.compute_inface_extreme_point(
                lmo,
                FrankWolfe.NegatingArray(ones(n)),
                x_fixed,
            ),
        ) == lmo.right_side

        @test norm(FrankWolfe.compute_inface_extreme_point(lmo_MOI, -ones(n), x_fixed)) ==
              lmo.right_side
        @test norm(FrankWolfe.compute_inface_extreme_point(lmo_MOI, ones(n), x_fixed)) ==
              lmo.right_side
        @test norm(
            FrankWolfe.compute_inface_extreme_point(
                lmo_MOI,
                FrankWolfe.NegatingArray(ones(n)),
                x_fixed,
            ),
        ) == lmo.right_side

        # all point towards zero except the coordinate fixed to 0
        d_test = -ones(n)
        d_test[3] = 10
        FrankWolfe.compute_inface_extreme_point(lmo, d_test, x_fixed)
    end
    @testset "Probability simplex" begin
        lmo = FrankWolfe.ProbabilitySimplexLMO(5.0)
        n = 5
        lmo_MOI = FrankWolfe.convert_mathopt(lmo, o; dimension=n)
        # x in relative interior
        x = fill(1.0, n)
        # creating realistic directions as pairwise
        v1 = FrankWolfe.compute_extreme_point(lmo, randn(rng, n))
        # making sure the two are different
        v2 = FrankWolfe.compute_extreme_point(lmo, v1)
        d = v1 - v2
        gamma_max = FrankWolfe.dicg_maximum_step(lmo, d, x)
        gamma_max_MOI = FrankWolfe.dicg_maximum_step(lmo_MOI, d, x)
        @test gamma_max > 0
        @test gamma_max_MOI > 0
        x2 = x - gamma_max * d
        x2_MOI = x - gamma_max_MOI * d
        @test count(iszero, x2) >= 1
        @test count(iszero, x2_MOI) >= 1
        @test sum(x2) ≈ lmo.right_side
        @test sum(x2_MOI) ≈ lmo.right_side
        idx_zero = v1.val_idx
        @test x2[idx_zero] == 0
        @test x2_MOI[idx_zero] == 0
        # in-face away vertex: should not be the fixed coordinate
        d2 = zeros(n)
        d2[idx_zero] = 1
        v3 = FrankWolfe.compute_inface_extreme_point(lmo, -d2, x2)
        v3_MOI = FrankWolfe.compute_inface_extreme_point(lmo_MOI, -d2, x2)
        val_idx = findall(x -> x !== 0, v3_MOI)
        @test v3.val_idx != idx_zero
        @test val_idx != idx_zero
    end
end

@testset "Birkhoff polytope" begin
    n = 4
    d = randn(rng, n, n)
    lmo = FrankWolfe.BirkhoffPolytopeLMO()
    lmo_MOI = FrankWolfe.convert_mathopt(lmo, o; dimension=n)
    x = ones(n, n) ./ n
    # test without fixings
    v_if = FrankWolfe.compute_inface_extreme_point(lmo, d, x)
    v_if_vec = FrankWolfe.compute_inface_extreme_point(lmo, vec(d), vec(x))
    @test vec(v_if) ≈ v_if_vec
    v_if_MOI = FrankWolfe.compute_inface_extreme_point(lmo_MOI, d, x)
    v_fw = FrankWolfe.compute_extreme_point(lmo, d)
    @test norm(v_fw - v_if) ≤ n * eps()
    @test norm(v_fw - v_if_MOI) ≤ n * eps()
    fixed_col = 2
    fixed_row = 3
    # fix one transition and renormalize
    x2 = copy(x)
    x2[:, fixed_col] .= 0
    x2[fixed_row, :] .= 0
    x2[fixed_row, fixed_col] = 1
    x2 = x2 ./ sum(x2, dims=1)
    v_fixed = FrankWolfe.compute_inface_extreme_point(lmo, d, x2)
    v_fixed_MOI = FrankWolfe.compute_inface_extreme_point(lmo_MOI, d, x2)
    @test v_fixed[fixed_row, fixed_col] == 1
    @test v_fixed_MOI[fixed_row, fixed_col] == 1
    # If matrix is already a vertex, away-step can give only itself
    @test norm(FrankWolfe.compute_inface_extreme_point(lmo, d, v_fixed) - v_fixed) ≤ eps()
    @test norm(FrankWolfe.compute_inface_extreme_point(lmo_MOI, d, v_fixed) - v_fixed) ≤ eps()
    # fixed a zero only
    x3 = copy(x)
    x3[4, 3] = 0
    # fixing zeros by creating a cycle 4->3->1->4->4
    x3[4, 4] += 1 / n
    x3[1, 4] -= 1 / n
    x3[1, 3] += 1 / n
    v_zero = FrankWolfe.compute_inface_extreme_point(lmo, d, x3)
    v_zero_MOI = FrankWolfe.compute_inface_extreme_point(lmo_MOI, d, x3)
    @test v_zero[4, 3] == 0
    @test v_zero[1, 4] == 0
    @test v_zero_MOI[4, 3] == 0
    @test v_zero_MOI[1, 4] == 0
end

@testset "DICG standard run" begin
    n = 100
    xref = fill(0.4, n)
    function f(x)
        return 1 / 2 * (norm(x)^2 - 2 * dot(x, xref) + norm(xref)^2)
    end
    function grad!(storage, x)
        @. storage = x - xref
    end

    @testset "Non-improving descent direction termination" begin
        cube = FrankWolfe.ZeroOneHypercubeLMO()
        cube_MOI = FrankWolfe.convert_mathopt(cube, o; dimension=n)
        x0 = ones(n)

        # At certain iterates, the gradient is zero.
        # In such cases, the line search should return zero.
        res = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_MOI = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube_MOI,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_fw = FrankWolfe.frank_wolfe(f, grad!, cube, copy(x0), verbose=false, trajectory=true)

        res_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_lazy_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            lazy=true,
            verbose=false,
            trajectory=true,
        )

        res_strong_lazy_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            lazy=true,
            use_strong_lazy=true,
            verbose=false,
            trajectory=true,
        )

        if res_fw[4] <= 1e-7
            @test norm(res[1] - res_fw[1]) ≤ n * 1e-4
            @test norm(res_MOI[1] - res_fw[1]) ≤ n * 1e-4
        end
        @test norm(res[1] - res_blended[1]) ≤ n * 1e-4
        @test norm(res[1] - res_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res[1] - res_strong_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_strong_lazy_blended[1]) ≤ n * 1e-4
        @test res.status == FrankWolfe.STATUS_OPTIMAL
        @test res_MOI.status == FrankWolfe.STATUS_OPTIMAL
        @test res_blended.status == FrankWolfe.STATUS_OPTIMAL
        @test res_lazy_blended.status == FrankWolfe.STATUS_OPTIMAL
        @test res_strong_lazy_blended.status == FrankWolfe.STATUS_OPTIMAL
    end

    @testset "Zero-one cube" begin
        cube = FrankWolfe.ZeroOneHypercubeLMO()
        cube_MOI = FrankWolfe.convert_mathopt(cube, o; dimension=n)
        x0 = FrankWolfe.compute_extreme_point(cube, randn(rng, n))

        res = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_MOI = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube_MOI,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_fw = FrankWolfe.frank_wolfe(f, grad!, cube, copy(x0), verbose=false, trajectory=true)

        res_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            verbose=false,
            trajectory=true,
        )

        res_lazy_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            lazy=true,
            verbose=false,
            trajectory=true,
        )

        res_strong_lazy_blended = FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            cube,
            copy(x0),
            lazy=true,
            use_strong_lazy=true,
            verbose=false,
            trajectory=true,
        )

        if res_fw[4] <= 1e-7
            @test norm(res[1] - res_fw[1]) ≤ n * 1e-4
            @test norm(res_MOI[1] - res_fw[1]) ≤ n * 1e-4
        end
        @test norm(res[1] - res_blended[1]) ≤ n * 1e-4
        @test norm(res[1] - res_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res[1] - res_strong_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_lazy_blended[1]) ≤ n * 1e-4
        @test norm(res_MOI[1] - res_strong_lazy_blended[1]) ≤ n * 1e-4
    end

    @testset "LMO: $lmo" for lmo in (
        FrankWolfe.UnitSimplexLMO(1.0),
        FrankWolfe.ProbabilitySimplexLMO(1.0),
        FrankWolfe.convert_mathopt(FrankWolfe.UnitSimplexLMO(1.0), o; dimension=n),
        FrankWolfe.convert_mathopt(FrankWolfe.ProbabilitySimplexLMO(1.0), o; dimension=n),
    )
        lmo = FrankWolfe.UnitSimplexLMO(1.0)

        x0_simplex = FrankWolfe.compute_extreme_point(lmo, randn(rng, n))
        res_di = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo,
            x0_simplex,
            verbose=false,
            trajectory=true,
            epsilon=1e-10,
        )
        x0_simplex = FrankWolfe.compute_extreme_point(lmo, randn(rng, n))
        res_fw = FrankWolfe.frank_wolfe(
            f,
            grad!,
            lmo,
            x0_simplex,
            verbose=false,
            trajectory=true,
            epsilon=1e-10,
        )
        @test f(res_di[1]) < f(res_fw[1]) + 1e-4
    end

    @testset "Birkhoff polytope" begin
        n = 10
        lmo = FrankWolfe.BirkhoffPolytopeLMO()
        lmo_MOI = FrankWolfe.convert_mathopt(lmo, o; dimension=n)
        x0_bk = FrankWolfe.compute_extreme_point(lmo, randn(rng, n, n))
        f0(X) = 1 / 2 * sum(abs2, X)
        grad0!(storage, X) = storage .= X
        # Use epsilon=1e-7 because GLPKs default tolerance is 1e-7
        res_di = FrankWolfe.decomposition_invariant_conditional_gradient(
            f0,
            grad0!,
            lmo,
            x0_bk,
            verbose=false,
            trajectory=true,
            epsilon=1e-7,
        )
        res_di_MOI = FrankWolfe.decomposition_invariant_conditional_gradient(
            f0,
            grad0!,
            lmo_MOI,
            x0_bk,
            verbose=false,
            trajectory=true,
            epsilon=1e-7,
        )
        res_fw = FrankWolfe.frank_wolfe(
            f0,
            grad0!,
            lmo,
            x0_bk,
            verbose=false,
            trajectory=true,
            epsilon=1e-7,
        )
        @test norm(res_di[1] - res_fw[1]) <= 1e-6
        @test norm(res_di_MOI[1] - res_fw[1]) <= 1e-6
    end
end

@testset "DICG Hypersimplex $n $K" for n in (20, 500, 10000), K in (1, n ÷ 10, n ÷ 2)
    for lmo in (FrankWolfe.HyperSimplexLMO(K, 3.0), FrankWolfe.UnitHyperSimplexLMO(K, 3.0))
        K = 4
        n = 10
        lmo = FrankWolfe.HyperSimplexLMO(K, 3.0)
        xref = fill(0.4, n)
        function f(x)
            return 1 / 2 * (norm(x)^2 - 2 * dot(x, xref) + norm(xref)^2)
        end
        function grad!(storage, x)
            @. storage = x - xref
        end
        res_fw = FrankWolfe.frank_wolfe(
            f,
            grad!,
            lmo,
            FrankWolfe.compute_extreme_point(lmo, randn(rng, n)),
        )
        res_dicg = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo,
            FrankWolfe.compute_extreme_point(lmo, randn(rng, n)),
        )
        @test norm(res_fw.x - res_dicg.x) ≤ 1e-4
        lmo_tracking = FrankWolfe.TrackingLMO(lmo)
        res_dicg_tracking = FrankWolfe.decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo_tracking,
            FrankWolfe.compute_extreme_point(lmo, randn(rng, n)),
        )
        @test norm(res_dicg_tracking.x - res_dicg.x) ≤ 1e-4
    end
end

struct CountingSecant <: FrankWolfe.LineSearchMethod
    secant::FrankWolfe.Secant
    calls::Vector{Int}
end

FrankWolfe.build_linesearch_workspace(ls::CountingSecant, x, g) =
    FrankWolfe.build_linesearch_workspace(ls.secant, x, g)

function FrankWolfe.perform_line_search(ls::CountingSecant, t, args...)
    push!(ls.calls, t)
    return FrankWolfe.perform_line_search(ls.secant, t, args...)
end

@testset "SC-DICG" begin
    lmo = FrankWolfe.ZeroOneHypercubeLMO()

    @testset "Geometric step bounds" begin
        # Unequal nonzero magnitudes rule out scaled differences of 0–1 vertices.
        x = [0.25, 0.25, 0.5]
        d = [0.25, 0.25, -0.5]
        birkhoff_x = [0.25 0.25 0.5; 0.25 0.25 0.5; 0.5 0.5 0.0]
        birkhoff_d = [0.25 0.25 -0.5; -0.25 -0.25 0.5; 0.0 0.0 0.0]
        cube_moi = FrankWolfe.convert_mathopt(lmo, GLPK.Optimizer(); dimension=3)
        in_box(z) = all(v -> -1e-12 <= v <= 1 + 1e-12, z)
        in_simplex(z) = in_box(z) && sum(z) <= 1 + 1e-12
        in_probability_simplex(z) = in_box(z) && sum(z) ≈ 1
        in_birkhoff(z) = in_box(z) && all(sum(z; dims=1) .≈ 1) && all(sum(z; dims=2) .≈ 1)

        cases = (
            (lmo, x, d, in_box),
            (FrankWolfe.TrackingLMO(lmo), x, d, in_box),
            (cube_moi, x, d, in_box),
            (FrankWolfe.UnitSimplexLMO(1.0), x, d, in_simplex),
            (FrankWolfe.UnitSimplexLMO(1.0), x, sparse(d), in_simplex),
            (FrankWolfe.ProbabilitySimplexLMO(1.0), x, d, in_probability_simplex),
            (FrankWolfe.UnitHyperSimplexLMO(1, 1.0), x, d, in_simplex),
            (FrankWolfe.HyperSimplexLMO(1, 1.0), x, d, in_probability_simplex),
            (FrankWolfe.BirkhoffPolytopeLMO(), birkhoff_x, birkhoff_d, in_birkhoff),
        )
        for (oracle, point, direction, feasible) in cases
            @testset "$(typeof(oracle)), $(typeof(direction))" begin
                for expected in (0.5, 1.0, 2.0)
                    ray = direction / expected
                    bound = FrankWolfe.dicg_maximum_step(oracle, ray, point)
                    @test bound ≈ expected
                    @test feasible(point - bound * ray)
                    @test !feasible(point - 1.01 * bound * ray)
                    algorithm_bound = FrankWolfe._dicg_linesearch_bound(oracle, ray, point)
                    @test algorithm_bound ≈ (oracle === cube_moi ? expected : min(1.0, expected))
                end
                boundary = point - direction
                @test iszero(FrankWolfe.dicg_maximum_step(oracle, direction, boundary))
                @test feasible(boundary)
                # The zero ray leaves the point feasible for every finite step.
                @test FrankWolfe.dicg_maximum_step(oracle, zero(direction), point) == Inf
                @test FrankWolfe._dicg_linesearch_bound(oracle, zero(direction), point) == 1
            end
        end

        # A sparse direction can hit the sum constraint before any coordinate bound.
        simplex = FrankWolfe.UnitSimplexLMO(1.0)
        ray = sparse([-1.0, 0.0])
        point = [0.25, 0.25]
        @test FrankWolfe.dicg_maximum_step(simplex, ray, point) == 0.5

        # MOI still ignores slopes within its configured tolerance.
        small_ray = [1e-7, 0.0, 0.0]
        @test FrankWolfe._dicg_linesearch_bound(cube_moi, small_ray, x) == 1
        @test FrankWolfe.dicg_maximum_step(cube_moi, small_ray, x) == Inf
        @test FrankWolfe.dicg_maximum_step(
            cube_moi, small_ray, x; tol=1e-8,
        ) ≈ 2.5e6

        # Reusing the cube oracle applies its approximate upper-face check.
        near_boundary = [1 - 1e-10, 0.5]
        @test iszero(FrankWolfe.dicg_maximum_step(lmo, [-1.0, 0.0], near_boundary))
        @test iszero(FrankWolfe.dicg_maximum_step(
            FrankWolfe.BirkhoffPolytopeLMO(), [-0.5 0.5; 0.5 -0.5],
            [1 - 1e-10 1e-10; 1e-10 1 - 1e-10],
        ))
    end

    @testset "Secant correction" begin
        weights = [1.0, 3.0]
        target = [0.6, 0.7]
        f(x) = sum(weights .* abs2.(x .- target)) / 2
        grad!(g, x) = g .= weights .* (x .- target)
        for memory_mode in (FrankWolfe.InplaceEmphasis(), FrankWolfe.OutplaceEmphasis()),
            safeguard in (true, false)

            x0 = [0.4, 0.4]
            line_search = CountingSecant(FrankWolfe.Secant(), Int[])
            directions = Vector{Float64}[]
            function callback(state, a, s)
                if state.step_type != FrankWolfe.ST_LAST
                    push!(directions, copy(state.d))
                end
                return true
            end
            result = secant_conjugate_decomposition_invariant_conditional_gradient(
                f,
                grad!,
                lmo,
                x0;
                safeguard=safeguard,
                line_search=line_search,
                max_iteration=2,
                memory_mode=memory_mode,
                callback=callback,
            )
            @test result.status == FrankWolfe.STATUS_OPTIMAL
            @test result.x ≈ target
            @test result.dual_gap <= 1e-7
            @test length(directions) == 2
            @test line_search.calls == [1, 2]
            @test dot(directions[2], weights .* directions[1]) ≈ 0 atol = 1e-12
            @test x0 == [0.4, 0.4]
        end
    end

    @testset "Reject numerically unresolved secant corrections" begin
        point = [0.25, 0.75]
        gradient = [1.0, 0.0]
        base = [1.0, -1.0]
        direction = sqrt(eps(Float64)) / 2 .* base
        problem = (; lmo, diagnostics=nothing)
        workspace = FrankWolfe.build_linesearch_workspace(FrankWolfe.Secant(), point, gradient)
        result = FrankWolfe._sc_correction_step(
            problem,
            direction,
            base,
            workspace,
            point,
            similar(point),
            gradient,
            0.0,
            0,
            1,
        )
        @test result === nothing
    end

    @testset "Two-history secant correction" begin
        # A nonsymmetric system with differently scaled columns.
        coefficients = FrankWolfe._sc2_coefficients(4e-20, 1e20, 2e-20, 3e20, 9.0, 7.0)
        @test coefficients !== nothing
        beta1, beta2 = coefficients
        @test 4e-20 * beta1 + 1e20 * beta2 ≈ 9.0
        @test 2e-20 * beta1 + 3e20 * beta2 ≈ 7.0
        @test FrankWolfe._sc2_coefficients(1e-20, 1e20, 1e-20, (1 + 1e-12) * 1e20, 1.0, 2.0) ===
              nothing
        @test FrankWolfe._sc2_coefficients(1.0, 0.0, 0.0, 1.0, Inf, 2.0) === nothing

        weights = [1.0, 3.0, 7.0]
        target = [0.64, 0.47, 0.68]
        x0 = fill(0.4, 3)
        f(x) = sum(weights .* abs2.(x .- target)) / 2
        grad!(g, x) = (@. g = weights * (x - target))

        @test_throws ArgumentError secant_conjugate_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo,
            x0;
            memory=3,
        )
        for memory_mode in (FrankWolfe.InplaceEmphasis(), FrankWolfe.OutplaceEmphasis())
            stats = FrankWolfe.SCDICGStats()
            gradients = Vector{Float64}[]
            function callback(state, args...)
                if state.step_type != FrankWolfe.ST_LAST
                    push!(gradients, copy(state.gradient))
                    if state.t == 3
                        @test abs(dot(state.d, gradients[3] - gradients[2])) <= 1e-12
                        @test abs(dot(state.d, gradients[2] - gradients[1])) <= 1e-12
                    end
                end
                return true
            end
            result = secant_conjugate_decomposition_invariant_conditional_gradient(
                f,
                grad!,
                lmo,
                x0;
                memory=2,
                memory_mode,
                stats,
                callback,
                epsilon=1e-10,
                max_iteration=3,
            )
            @test result.status == FrankWolfe.STATUS_OPTIMAL
            @test result.x ≈ target
            @test stats.iterations == 3
            @test stats.single_corrections == 1
            @test stats.double_corrections == 1
            @test stats.truncated_steps == 0
            @test stats.lmo_calls == 2 * stats.iterations + 1
        end

        solve(; kwargs...) = secant_conjugate_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo,
            x0;
            max_iteration=3,
            kwargs...,
        )
        @test solve() == solve(memory=1)
    end

    @testset "In-face drop followed by a pairwise step" begin
        target = [0.2, 1.5]
        f(x) = sum(abs2, x - target) / 2
        grad!(g, x) = g .= x .- target
        types = FrankWolfe.StepType[]
        function callback(state, a, s)
            push!(types, state.step_type)
            @test all(x -> 0 <= x <= 1, state.x)
            return true
        end
        result = secant_conjugate_decomposition_invariant_conditional_gradient(
            f, grad!, lmo, [0.0, 0.5]; callback=callback,
        )
        @test result.status == FrankWolfe.STATUS_OPTIMAL
        @test result.x ≈ [0.2, 1.0]
        @test types == [FrankWolfe.ST_DROP, FrankWolfe.ST_PAIRWISE, FrankWolfe.ST_LAST]

        stats = FrankWolfe.SCDICGStats()
        result_two = secant_conjugate_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo,
            [0.0, 0.5];
            memory=2,
            stats,
        )
        @test result_two == result
        @test stats.truncated_steps == 1
        @test stats.single_corrections == stats.double_corrections == 0

        result = secant_conjugate_decomposition_invariant_conditional_gradient(
            f, grad!, lmo, [0, 0]; line_search=FrankWolfe.FixedStep(0.0),
        )
        @test result.status == FrankWolfe.STATUS_SUBOPTIMAL
        @test result.x == [0, 0]
        @test result.dual_gap > 0

        # The unguarded global step hits the upper face and clears the history.
        unguarded = secant_conjugate_decomposition_invariant_conditional_gradient(
            f, grad!, lmo, [0.0, 0.5]; safeguard=false,
        )
        @test unguarded.status == FrankWolfe.STATUS_OPTIMAL
        @test unguarded.x ≈ [0.2, 1.0]
        @test unguarded.dual_gap <= 1e-7
    end

    @testset "Truncated correction falls back to a truncated global step" begin
        target = [0.4, 1.2]
        weights = [1.0, 2.0]
        f(x) = sum(weights .* abs2.(x .- target)) / 2
        grad!(g, x) = g .= weights .* (x .- target)
        line_search = CountingSecant(FrankWolfe.Secant(), Int[])
        result = secant_conjugate_decomposition_invariant_conditional_gradient(
            f, grad!, lmo, [0.2, 0.2]; safeguard=false, max_iteration=2, line_search,
        )
        # The corrected direction would instead hit the bound at [0.8, 1.0].
        @test result.x ≈ [13 / 15, 1.0]
        @test line_search.calls == [1, 2, 2]
    end

    @testset "Reject a truncated correction to an interior base step" begin
        target = [0.2, 1.2]
        weights = [2.0, 1.0]
        f(x) = sum(weights .* abs2.(x .- target)) / 2
        grad!(g, x) = g .= weights .* (x .- target)
        for safeguard in (true, false)
            result = secant_conjugate_decomposition_invariant_conditional_gradient(
                f, grad!, lmo, [0.1, 0.1]; safeguard=safeguard, max_iteration=2,
            )
            @test result.x ≈ [4 / 45, 44 / 45]
        end
    end

    @testset "Reject an uphill line-search step in either mode" begin
        target = [0.41, 0.42]
        x0 = [0.4, 0.4]
        f(x) = sum(abs2, x - target) / 2
        grad!(g, x) = g .= x .- target
        for safeguard in (true, false)
            result = secant_conjugate_decomposition_invariant_conditional_gradient(
                f, grad!, lmo, x0; safeguard=safeguard, line_search=FrankWolfe.FixedStep(1.0),
            )
            @test result.status == FrankWolfe.STATUS_SUBOPTIMAL
            @test result.x == x0
        end
    end

    @testset "FW-gap safeguard for an interior in-face step" begin
        target = [1.0, 0.6]
        f(x) = sum(abs2, x - target) / 2
        grad!(g, x) = g .= x .- target
        x0 = [0.0, 0.5]
        types = FrankWolfe.StepType[]
        callback(state, a, s) = push!(types, state.step_type)
        result = secant_conjugate_decomposition_invariant_conditional_gradient(
            f, grad!, lmo, x0; max_iteration=1, callback=callback,
        )
        @test result.status == FrankWolfe.STATUS_MAXITER
        @test types == [FrankWolfe.ST_REGULAR, FrankWolfe.ST_LAST]
        @test result.x ≈ [0.84, 0.92]
        @test result.dual_gap ≈ dot(result.x - target, result.x - result.v)
    end

    @testset "Probability simplex" begin
        target = [0.4, 0.6]
        f(x) = sum(abs2, x - target) / 2
        grad!(g, x) = g .= x .- target
        simplex = FrankWolfe.ProbabilitySimplexLMO(1.0)
        result = secant_conjugate_decomposition_invariant_conditional_gradient(
            f, grad!, simplex, [1.0, 0.0],
        )
        @test result.status == FrankWolfe.STATUS_OPTIMAL
        @test result.x ≈ target
    end

    @testset "Nonquadratic convex objectives on active faces" begin
        # Both targets lie on proper faces. The objectives include a quartic term.
        simplex = FrankWolfe.ProbabilitySimplexLMO(1.0)
        birkhoff = FrankWolfe.BirkhoffPolytopeLMO()
        cases = (
            (simplex, [0.2, 0.3, 0.5], [0.0, 0.4, 0.6],
             z -> all(v -> v >= -1e-12, z) && sum(z) ≈ 1),
            (birkhoff, fill(1 / 3, 3, 3), [0.6 0.4 0.0; 0.0 0.6 0.4; 0.4 0.0 0.6],
             z -> all(v -> v >= -1e-12, z) &&
                  all(sum(z; dims=1) .≈ 1) && all(sum(z; dims=2) .≈ 1)),
        )
        for (oracle, x0, target, feasible) in cases
            @testset "$(typeof(oracle))" begin
                f(x) = sum(v -> v^2 / 2 + v^4 / 4, x - target)
                grad!(g, x) = (@. g = (x - target) + (x - target)^3)
                objectives = Float64[]
                function callback(state, a, s)
                    @test feasible(state.x)
                    push!(objectives, f(state.x))
                    return true
                end
                result = secant_conjugate_decomposition_invariant_conditional_gradient(
                    f, grad!, oracle, x0; callback, epsilon=1e-7,
                )
                @test result.status == FrankWolfe.STATUS_OPTIMAL
                @test result.dual_gap <= 1e-7
                @test feasible(result.x)
                @test result.primal <= 1e-12
                @test result.primal <= last(objectives) + 1e-12
                @test all(v -> v <= 1e-12, diff(objectives))
            end
        end
    end

    @testset "Reject a correction with weak normalized descent before line search" begin
        x0 = [0.5, 0.5]
        H = [1.001 -0.9; -0.9 0.811]
        b = [-0.003, -0.001]
        f(x) = dot(x - x0, H * (x - x0)) / 2 + dot(b, x - x0)
        grad!(g, x) = (g .= H * (x - x0) + b)
        line_search = CountingSecant(FrankWolfe.Secant(), Int[])
        function callback(state, a, s)
            if state.t == 2 && state.step_type != FrankWolfe.ST_LAST
                d = a - s
                u = state.x - x0
                y = H * u
                corrected = d - (dot(d, y) / dot(u, y)) * u
                @test 0 < dot(state.gradient, corrected) / norm(corrected) <
                      dot(state.gradient, d) / (2 * norm(d))
                @test FrankWolfe.dicg_maximum_step(lmo, corrected, state.x) > 0
                @test state.d == d
            end
            return true
        end
        result = secant_conjugate_decomposition_invariant_conditional_gradient(
            f, grad!, lmo, x0; callback, line_search, max_iteration=2,
        )
        @test result.status == FrankWolfe.STATUS_MAXITER
        @test line_search.calls == [1, 2]
    end

    @testset "Rank-deficient convex quadratic" begin
        # The third coordinate is free at the optimum.
        weights = [1.0, 3.0, 0.0]
        target = [0.6, 0.7, 0.0]
        f(x) = sum(weights .* abs2.(x .- target)) / 2
        grad!(g, x) = (@. g = weights * (x - target))
        for free_coordinate in (0.25, 0.75)
            result = secant_conjugate_decomposition_invariant_conditional_gradient(
                f, grad!, lmo, [0.4, 0.4, free_coordinate],
            )
            @test result.status == FrankWolfe.STATUS_OPTIMAL
            @test result.dual_gap <= 1e-7
            @test result.x[1:2] ≈ target[1:2]
            @test 0 <= result.x[3] <= 1
        end
    end
end

end # module
