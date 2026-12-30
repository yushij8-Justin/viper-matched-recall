# Simplified independent cancer benchmark only. No input data.
z <- qnorm(0.975)
target <- 5
cat("n_cancers\tsd_pp\thalfwidth_pp\tn_for_5pp\tshift80_pp\n")
for (n in c(40, 72, 100)) for (s in c(10, 20, 30)) {
  h <- z*s/sqrt(n)
  n5 <- ceiling((z*s/target)^2)
  mde <- (z+qnorm(0.80))*s/sqrt(n)
  cat(sprintf("%d\t%d\t%.4f\t%d\t%.4f\n", n,s,h,n5,mde))
}
