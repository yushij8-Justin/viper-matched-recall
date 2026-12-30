#!/usr/bin/env Rscript
# Independent arithmetic audit from aggregate CSVs. No private input.
options(warn=2L)
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 1L)
q <- normalizePath(args[[1]], mustWork=TRUE)
read <- function(stem) read.csv(file.path(q, paste0(stem, ".csv")), stringsAsFactors=FALSE)
same <- function(x,y) {
  stopifnot(length(x)==length(y), all(is.finite(x)), all(is.finite(y)), max(abs(x-y)) <= 1e-8)
}
m <- read("primary")
p <- read("pairs")
z <- read("replicates")
h <- read("diagnostics")
s <- read("sensitivity")
stopifnot(nrow(m)==1, nrow(p)==720, nrow(s)==9, identical(z$draw,seq_len(20000L)),
          !anyDuplicated(p[c("scenario","panel","i","j")]), all(p$i!=p$j), all(p$C>0))
for (i in seq_len(nrow(s))) {
  x <- p[p$scenario==s$scenario[i],]
  stopifnot(nrow(x)==s$pairs[i], length(unique(c(x$i,x$j)))==s$readers[i])
  same(x$d, 100*(x$total_a_cancer-x$total_b_cancer)/x$C)
  same(x$overall_final, x$total_a_noncancer+x$total_a_cancer)
  same(x$overall_final, x$total_b_noncancer+x$total_b_cancer)
  same(x$K, x$a_cancer+x$a_noncancer)
  same(x$K, x$b_cancer+x$b_noncancer)
  same(x$only_a_cancer_pct-x$only_b_cancer_pct,x$d)
  same(100*(x$b_noncancer-x$a_noncancer)/x$C,x$d)
  same(mean(x$d), s$delta[i])
  same(s$delta[i]-m$delta, s$change[i])
  for (v in c('low','high','total_a_cancer_pct','total_b_cancer_pct',
              'total_a_noncancer_pct','total_b_noncancer_pct','overall_final_pct')) {
    same(mean(x[[v]]),s[[v]][i])
  }
}
a <- p[p$scenario=="main",]
case <- z$case_delta
joint <- z$joint_delta
quant <- function(x, prob) as.numeric(quantile(x,prob,type=7))
d <- mean(a$total_a_cancer_pct)-mean(a$total_b_cancer_pct)
hw <- qnorm(.975)*sd(case)
bounds <- pmax(-100,pmin(100,d+c(-1,1)*hw))
same(c(d, sd(case), hw, bounds), c(m$delta,m$SE,m$half_width,m$lower,m$upper))
same(c(mean(case),mean(case)-d,quant(case,c(.025,.975))),unlist(h[1,1:4]))
same(quant(joint,c(.025,.5,.975)),unlist(h[1,5:7]))
same(c(median(a$K),mean(a$K),mean(a$overlap_pct[a$K>0]),sum(a$m>a$r)),
     c(m$K_median,m$mean_K,m$mean_overlap_pct,m$partial_ties))
stopifnot(m$D==m$D_A+m$D_B-m$D_both, m$D==sum(read("strata")$discordant_cancers),
          m$target_met==(hw<=5), m$direction==if(m$D<10 || m$all_discordant_fixed || sd(case)<=1e-10)
            "descriptive_only" else if(bounds[1]>0) "A" else if(bounds[2]<0) "B" else "unresolved")
cat("PASS R recomputation from aggregate tables. 720 pairs, 9 scenarios, 20000 draws, absolute tolerance 1e-8.\n")
cat(sprintf("Delta %.12f pp, SE %.12f, half-width %.12f, approximate interval [%.12f, %.12f].\n",
            d,sd(case),hw,bounds[1],bounds[2]))
cat(sprintf("Joint central range [%.12f, %.12f] pp. This is a perturbation diagnostic.\n",
            quant(joint,.025),quant(joint,.975)))
