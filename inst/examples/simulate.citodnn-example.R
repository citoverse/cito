\donttest{
if(torch::torch_is_installed()){
library(cito)

set.seed(1)
n = 300
x = runif(n, -1, 1)
d = data.frame(x = x, y = rpois(n, exp(1 + x)))
m = dnn(y ~ x, data = d, loss = "poisson", epochs = 50L, verbose = FALSE)

head(fitted(m))
logLik(m)
summary(residuals(m, type = "pearson"))

# n x 250 matrix of simulated responses, e.g. for DHARMa::createDHARMa()
sims = simulate(m, nsim = 250)
dim(sims)
}
}
