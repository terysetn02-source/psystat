# lme4 / lmerTest references for mixed models and mice references for pooling. Run in this folder: Rscript ref_mixed_mi.R
suppressMessages({library(lme4); library(lmerTest); library(mice); library(jsonlite)})
out <- list(versions = sapply(c("lme4","lmerTest","mice"), function(p) as.character(packageVersion(p))))
save_fit <- function(f) { s <- summary(f); v <- as.data.frame(VarCorr(f))
  list(coef = data.frame(term = rownames(s$coefficients), s$coefficients, check.names = FALSE), vc = v, anova = data.frame(term = rownames(anova(f)), as.data.frame(anova(f)), check.names = FALSE),
       loglik = as.numeric(logLik(f)), aic = AIC(f), bic = BIC(f)) }
data(sleepstudy, package = "lme4"); set.seed(4)
sl <- sleepstudy; sl <- sl[-c(4, 17, 33, 58, 91, 120, 121, 150), ]          # unbalanced
sl$Shift <- c("early","late","night")[(as.integer(sl$Subject) %% 3) + 1]
write.csv(sl, "sleepstudy.csv", row.names = FALSE)
out$slope_reml <- save_fit(lmer(Reaction ~ Days + (Days | Subject), sl))
out$slope_ml <- save_fit(lmer(Reaction ~ Days + (Days | Subject), sl, REML = FALSE))
out$intercept <- save_fit(lmer(Reaction ~ Days + (1 | Subject), sl))
out$factor <- save_fit(lmer(Reaction ~ Days * Shift + (1 | Subject), sl, contrasts = NULL))
ic <- lm(Reaction ~ Days, sl); out$ranova <- as.data.frame(ranova(lmer(Reaction ~ Days + (1 | Subject), sl)))
fn <- lmer(Reaction ~ 1 + (1 | Subject), sl); out$null <- save_fit(fn)
if (requireNamespace("performance", quietly = TRUE)) { r <- performance::r2_nakagawa(lmer(Reaction ~ Days + (Days | Subject), sl)); out$r2 <- list(conditional = unname(r$R2_conditional), marginal = unname(r$R2_marginal)) }

imp <- mice(nhanes, m = 20, maxit = 10, seed = 1, printFlag = FALSE)
long <- complete(imp, "long"); write.csv(long, "nhanes_imputed.csv", row.names = FALSE); write.csv(nhanes, "nhanes.csv", row.names = FALSE, na = "")
fit <- with(imp, lm(chl ~ age + bmi)); p <- pool(fit)
out$pool_lm <- list(pooled = p$pooled, summary = summary(p, conf.int = TRUE), r2 = pool.r.squared(fit), D1 = D1(fit, with(imp, lm(chl ~ 1)))$result)
d <- long; big <- mice(boys[, c("age","hgt","wgt","bmi","tv")], m = 50, maxit = 10, seed = 2, printFlag = FALSE, method = "pmm")
write.csv(boys[, c("age","hgt","wgt","bmi","tv")], "boys.csv", row.names = FALSE, na = "")
out$boys <- summary(pool(with(big, lm(tv ~ age + bmi))))
write_json(out, "ref_mixed_mi.json", digits = 10, auto_unbox = TRUE, na = "null")
