# Fields in different units: probing step per field (h tuple), Gershgorin bound balanced by a scale per field or per
# entry (scale), round-off stopping measure, gershgorin_rows. References: the assembled matrix of a 2-field operator.
using JLArrays

# u (velocity-like, 3-point Laplacian) coupled to w ~ u/δ (rotation-like): unbalanced units, as a Cosserat (V, Ω) block
function res_uw!(R, x, δ)
    u, w = x; Ru, Rw = R; n = length(u)
    for i in 1:n
        ul = i > 1 ? u[i-1] : zero(eltype(u)); ur = i < n ? u[i+1] : zero(eltype(u))
        Ru[i] = 2u[i] - ul - ur + 0.5 * δ * w[i]
        Rw[i] = 0.5 * u[i] / δ + w[i] + 0.1 * (i > 1 ? w[i-1] : 0.0)
    end
end
function dense_uw(n, δ)
    A = zeros(2n, 2n)
    for j in 1:2n
        e = zeros(2n); e[j] = 1; R = (zeros(n), zeros(n))
        res_uw!(R, (e[1:n], e[n+1:end]), δ); A[:, j] = [R[1]; R[2]]
    end
    return A
end
gersh(A, s) = maximum(i -> sum(abs.(A[i, :]) .* s) / (abs(A[i, i]) * s[i]), axes(A, 1))

@testset "field scales" begin
    n, δ = 30, 1e-3
    A = dense_uw(n, δ); λ = maximum(real, eigvals(Diagonal(1 ./ diag(A)) * A))
    x = (zeros(n), zeros(n)); R = (zeros(n), zeros(n))

    @testset "per-field h" begin
        g1 = probe(res_uw!, R, x, δ; base=:zero)
        g2 = probe(res_uw!, R, x, δ; base=:zero, h=(1.0, 1e-4))
        @test all(map((a, b) -> isapprox(a, b; rtol=1e-8), g1.D, g2.D))
        @test all(map((a, b) -> isapprox(a, b; rtol=1e-8), g1.G, g2.G))
        @test_throws ArgumentError probe(res_uw!, R, x, δ; h=(1.0, 1.0, 1.0))
        @test_throws ArgumentError probe(res_uw!, R, x, δ; h=(1.0, -1.0))
    end

    @testset "scaled Gershgorin bound" begin
        s  = [ones(n); fill(1/δ, n)]
        g0 = λmax_gershgorin(res_uw!, R, x, δ; base=:zero)
        g1 = λmax_gershgorin(res_uw!, R, x, δ; base=:zero, scale=(1.0, 1/δ))
        g2 = λmax_gershgorin(res_uw!, R, x, δ; base=:zero, scale=(ones(n), fill(1/δ, n)))
        @test g0.λmax ≈ gersh(A, ones(2n))
        @test g1.λmax ≈ gersh(A, s)
        @test g2.λmax ≈ g1.λmax
        @test g1.λmax < g0.λmax / 100 && g1.λmax ≥ λ        # balanced: still an upper bound, orders of magnitude tighter
        @test all(map(==, g0.D, g1.D))                       # the diagonal does not depend on the scale
        @test [g1.G[1]; g1.G[2]] ≈ [sum(abs.(A[i, :]) .* s) for i in 1:2n]
        # unpreconditioned bound: max Σ_j |A_ij| s_j / s_i
        g3 = λmax_gershgorin(res_uw!, R, x, δ; base=:zero, scale=(1.0, 1/δ), preconditioned=false)
        @test g3.λmax ≈ maximum(i -> sum(abs.(A[i, :]) .* s) / s[i], 1:2n)
        # per-entry scale (graded grid: s_w = s_u/Δy_i)
        Δy = range(1.0, 5.0, length=n) .* δ
        se = [ones(n); 1 ./ Δy]
        g4 = λmax_gershgorin(res_uw!, R, x, δ; base=:zero, scale=(ones(n), 1 ./ collect(Δy)))
        @test g4.λmax ≈ gersh(A, se)
        @test_throws ArgumentError λmax_gershgorin(res_uw!, R, x, δ; scale=(1.0, 0.0))
        @test_throws ArgumentError probe(res_uw!, R, x, δ; scale=(1.0, -1.0))
        @test_throws ArgumentError probe(res_uw!, R, x, δ; scale=(ones(n), zeros(n)))
        @test_throws DimensionMismatch probe(res_uw!, R, x, δ; scale=(ones(n), ones(n+1)))
    end

    @testset "zero field scale: row sums without that field" begin
        g = probe(res_uw!, R, x, δ; base=:zero, scale=(2.0, 0.0))
        @test [g.G[1]; g.G[2]] ≈ [sum(abs.(A[i, 1:n])) * 2 for i in 1:2n]
        @test all(map(==, g.D, probe(res_uw!, R, x, δ; base=:zero).D))
    end

    @testset "gershgorin_rows" begin
        g0 = λmax_gershgorin(res_uw!, R, x, δ; base=:zero)
        r  = gershgorin_rows(g0; n=3)
        @test length(r) == 3 && r[1].ratio ≈ g0.λmax && issorted([q.ratio for q in r]; rev=true)
        @test all(q -> q.field == 2, r)                      # the w rows set the unbalanced bound
        g1 = λmax_gershgorin(res_uw!, R, x, δ; base=:zero, scale=(1.0, 1/δ))
        @test gershgorin_rows(g1; scale=(1.0, 1/δ))[1].ratio ≈ g1.λmax
    end

    @testset "round-off measure" begin
        # residual at round-off of A x: G = Σ_j |A_ij| |x_j| from a probe with scale = field magnitudes
        u = randn(n) .* 1e3; w = randn(n) .* 1e3/δ; xs = (u, w)
        g = probe(res_uw!, R, (zeros(n), zeros(n)), δ; base=:zero, scale=(maximum(abs, u), maximum(abs, w)))
        Rr = map(c -> eps() .* c .* randn(length(c)), g.G)   # residual at the round-off level
        sc = StoppingCriterion(; rtol=1e-12, atol=1e-12, measures=(:rel, :roundoff))
        set_reference!(sc, (1.0, 1.0))
        residual_error!(sc, Rr; G=g.G)
        @test sc.converged && all(<(10), sc.roff)
        residual_error!(sc, map(c -> 1e6 .* c, Rr); G=g.G)   # far above round-off: not converged
        @test !sc.converged
        @test_throws ArgumentError residual_error!(sc, Rr)   # :roundoff needs G
        @test_throws ArgumentError StoppingCriterion(; measures=:roundoff, roundoff=-1)
        @test StoppingCriterion(; measures=:roundoff).rofftol == 100
    end

    @testset "JLArrays (GPU code path)" begin
        # residual written with broadcasts (no scalar indexing): w couples to u only through the diagonal
        res_b!(R, x, δ) = (R[1] .= 2 .* x[1] .+ 0.5δ .* x[2]; R[2] .= 0.5 ./ δ .* x[1] .+ x[2]; nothing)
        xg = (JLArray(zeros(n)), JLArray(zeros(n))); Rg = (JLArray(zeros(n)), JLArray(zeros(n)))
        g1 = λmax_gershgorin(res_b!, Rg, xg, δ; base=:zero, scale=(1.0, 1/δ))
        g2 = λmax_gershgorin(res_b!, Rg, xg, δ; base=:zero, scale=(JLArray(ones(n)), JLArray(fill(1/δ, n))))
        gc = λmax_gershgorin(res_b!, (zeros(n), zeros(n)), (zeros(n), zeros(n)), δ; base=:zero, scale=(1.0, 1/δ))
        @test g1.λmax ≈ 1.5 && g2.λmax ≈ 1.5 && gc.λmax ≈ 1.5   # rows u: (2 + 0.5)/2, w: (0.5 + 1)/1 (balanced)
    end
end
