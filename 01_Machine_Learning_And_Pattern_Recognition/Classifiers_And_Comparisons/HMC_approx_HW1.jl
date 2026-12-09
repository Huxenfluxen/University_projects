using Plots
using Distributions, Random

# Defining Hamiltonian Monte Carlo

# U = (θ, n1, n0) -> -n1*log(θ) - n0*log(1 - θ) - θ + log(exp(1) -1) # Potential energy
# grad_U = (θ, n1, n0) -> -n1/(θ) + n0/(1 - θ) - 1
# K = (p) -> p^2/2 # Kinetic energy
# H  = (p, θ, n1, n0) -> K(p) + U(θ, n1, n0) # Hamiltonian

function leapFrog(grad_U, θ_0, n1, n0, p_0, ϵ, L)
    θ = θ_0
    p = p_0 - (ϵ/2) * grad_U(θ, n1, n0);

    for m = 1:L
        θ += ϵ * p
        if θ <= 0_0 || θ >= 1.0
            return θ, p, false # Avoiding θ goin out of bounds [0,1]. Must reject proposal if this happens
        end
        if m!= L
            p -= ϵ * grad_U(θ, n1, n0)
        end
        p -= (ϵ/2) * grad_U(θ, n1, n0) # Final half step for momentum
    end
    return θ, -p, true
end

function HMC(H, grad_U, n1, n0, num_samples=1000, L=10, ε=0.01, θ_0=0.5)
    θ = zeros(num_samples)
    θ[1] = θ_0
    acceptance = 0

    for i = 2:num_samples
        p_old = randn()
        θ_new, p_new, accepted = leapFrog(grad_U, θ[i-1], n1, n0, p_old, ε, L)

        if accepted
            α = min(1, exp(H(p_old, θ[i-1], n1, n0) - H(p_new, θ_new, n1, n0)))

            if rand() <= α
                θ[i] = θ_new
                acceptance += 1
                continue
            end
        end
        θ[i] = θ[i-1]
    end

    acceptance_rate = acceptance/(num_samples - 1)
    println("Acceptance rate: ", acceptance_rate)
    return θ
end
