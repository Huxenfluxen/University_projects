using Plots
using Distributions, Random
using QuadGK
include("HMC_approx_HW1.jl")

n1 = 3
n0 = 7
# HMC parameters
num_samples = 100000  # # of samples for HMC
L = 25  # # of Leapfrof steps
ε = 0.01  # step size
θ_0 = 0.5  # Initial value of θ for HMC
U = (θ, n1, n0) -> -n1*log(θ) - n0*log(1 - θ) - θ + log(exp(1) -1) # Potential energy
grad_U = (θ, n1, n0) -> -n1/(θ) + n0/(1 - θ) - 1
K = (p) -> p^2/2 # Kinetic energy
H  = (p, θ, n1, n0) -> K(p) + U(θ, n1, n0) # Hamiltonian

θ = 0:0.01:1    # θ interval

prior_θ = exp.(θ)/(exp(1) - 1)
likelihood_θ = ((ones(length(θ))- θ).^7).* θ.^3
normalization_factor = quadgk(x -> exp(x)/(exp(1) - 1) * ((1 - x)^n0) * (x^n1), 0, 1)[1]
post_θ = prior_θ .* likelihood_θ / normalization_factor # True posterior

θ_map = (-9+sqrt(93))/2 # MAP for n1 = 3, n0 = 7
A = n0/(1-θ_map)^2 + n1/(θ_map)^2

dist = Normal(θ_map, 1/sqrt(A))
y = pdf.(dist, θ)

θ_hmc = HMC(H, grad_U, n1, n0, num_samples, L, ε, θ_0)

plot(θ, post_θ, linewidth=3, label="True distribution", xlabel="θ", ylabel="Posterior", title="True vs Laplace and HMC", legend=:topright)
plot!(θ, y, label="Laplace Approximation", linewidth=3)
histogram!(θ_hmc, bins=100, normalize=true, alpha=0.5, label="HMC Samples")

savefig("True_vs_Laplace_vs_HMC.png")
