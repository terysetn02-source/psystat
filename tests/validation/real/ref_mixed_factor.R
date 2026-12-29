# Time (3 occasions) x condition on examples/experiment_example.csv: lmerTest reference for categorical predictors
library(lmerTest); library(jsonlite)
d <- read.csv("../../../examples/experiment_example.csv")
occ <- c("prejudice_pre", "prejudice_post", "prejudice_followup")
long <- do.call(rbind, lapply(seq_along(occ), function(k) data.frame(person = seq_len(nrow(d)), condition = factor(d$condition),
                              Time = factor(occ[k], levels = occ), Score = d[[occ[k]]])))
long <- na.omit(long)
fit <- lmer(Score ~ Time * condition + (1 | person), long)
co <- as.data.frame(coef(summary(fit))); an <- as.data.frame(anova(fit, type = 3))
write_json(list(coef = unname(as.matrix(co)), anova = unname(as.matrix(an[, c("F value", "NumDF", "DenDF", "Pr(>F)")])),
                loglik = as.numeric(logLik(fit)), n = nobs(fit)), "ref_mixed_factor.json", digits = 10, auto_unbox = TRUE)
