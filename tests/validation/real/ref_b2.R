suppressMessages({library(jsonlite);library(MASS);library(nnet);library(car);library(psych);library(BayesFactor);library(glmnet)})
R <- list()
# --- datasets
bo <- Boston[,c("medv","lstat","rm","crim")]; write.csv(bo,"boston.csv",row.names=FALSE)
bw <- birthwt; write.csv(bw,"birthwt.csv",row.names=FALSE)
hs <- housing[rep(seq_len(nrow(housing)),housing$Freq),]; hs$SatN <- as.integer(hs$Sat); hs$InflN <- as.integer(hs$Infl); hs$ContN <- as.integer(hs$Cont=="High"); hs$TypeN <- as.integer(hs$Type)
write.csv(hs[,c("SatN","InflN","ContN","TypeN")],"housing.csv",row.names=FALSE)
write.csv(cars,"cars.csv",row.names=FALSE)
bf <- bfi[,c(paste0("N",1:5),paste0("A",1:5))]; write.csv(bf,"bfi_na.csv",row.names=FALSE,na="")
write.csv(bfi[,1:25],"bfi25.csv",row.names=FALSE,na="")
# --- linear hierarchical regression (block1: lstat+rm ; block2: crim)
m1 <- lm(medv~lstat+rm,bo); m2 <- lm(medv~lstat+rm+crim,bo); s2 <- summary(m2); cf <- s2$coefficients; an <- anova(m1,m2)
sb <- coef(m2)[-1]*apply(bo[,c("lstat","rm","crim")],2,sd)/sd(bo$medv)
R$reg_boston <- list(coef=as.list(setNames(cf[,1],rownames(cf))), se=as.list(setNames(cf[,2],rownames(cf))), t=as.list(setNames(cf[,3],rownames(cf))), p=as.list(setNames(cf[,4],rownames(cf))), beta=as.list(sb), r2_1=summary(m1)$r.squared, r2_2=s2$r.squared, adjr2=s2$adj.r.squared, F=unname(s2$fstatistic[1]), dF=an$F[2], dFp=an$`Pr(>F)`[2], vif=as.list(vif(m2)), dw=durbinWatsonTest(m2)$dw, ci_lstat=as.numeric(confint(m2)["lstat",]))
# --- logistic birthwt
g <- glm(low~age+lwt+smoke,binomial,bw); sg <- summary(g)$coefficients; n <- nrow(bw)
n0 <- g$null.deviance; n1 <- g$deviance; yh <- fitted(g); cy <- cut(yh,breaks=quantile(yh,probs=seq(0,1,.1)),include.lowest=TRUE); o1 <- xtabs(cbind(1-bw$low,bw$low)~cy); e1 <- xtabs(cbind(1-yh,yh)~cy); hl <- sum(((o1-e1)^2)/e1)
auc <- { r <- rank(yh); (sum(r[bw$low==1]) - sum(bw$low==1)*(sum(bw$low==1)+1)/2)/(sum(bw$low==1)*sum(bw$low==0)) }
R$logit_bw <- list(coef=as.list(setNames(sg[,1],rownames(sg))), se=as.list(setNames(sg[,2],rownames(sg))), p=as.list(setNames(sg[,4],rownames(sg))), OR=as.list(setNames(exp(sg[,1]),rownames(sg))), m2ll0=n0, m2ll=n1, chi2=n0-n1, nagelkerke=(1-exp((n1-n0)/n))/(1-exp(-n0/n)), coxsnell=1-exp((n1-n0)/n), mcfadden=1-n1/n0, hl=hl, hl_p=pchisq(hl,8,lower.tail=FALSE), auc=auc, acc=mean((yh>.5)==bw$low))
# --- multinomial birthwt race ~ age+lwt+bwt
bw$racef <- factor(bw$race); mm <- multinom(racef~age+lwt+bwt,bw,trace=FALSE,maxit=500); sm <- summary(mm); 
R$multinom_bw <- list(coef2=as.list(sm$coefficients[1,]), coef3=as.list(sm$coefficients[2,]), se2=as.list(sm$standard.errors[1,]), se3=as.list(sm$standard.errors[2,]), dev=deviance(mm), dev0=deviance(multinom(racef~1,bw,trace=FALSE)))
# --- ordinal housing Sat ~ InflN + ContN
po <- polr(factor(SatN,ordered=TRUE)~InflN+ContN,hs,Hess=TRUE); sp <- summary(po); ct <- coef(sp)
R$polr_hs <- list(b_InflN=ct["InflN",1], se_InflN=ct["InflN",2], b_ContN=ct["ContN",1], se_ContN=ct["ContN",2], th1=ct["1|2",1], th2=ct["2|3",1], dev=deviance(po), n=nrow(hs))
# --- polynomial cars
pl <- lm(dist~speed+I(speed^2),cars); sp2 <- summary(pl)
R$poly_cars <- list(coef=as.list(setNames(sp2$coefficients[,1],rownames(sp2$coefficients))), p=as.list(setNames(sp2$coefficients[,4],rownames(sp2$coefficients))), r2=sp2$r.squared, adjr2=sp2$adj.r.squared, F=unname(sp2$fstatistic[1]))
# --- mediation mtcars: x=wt, m=hp, y=mpg
a <- lm(hp~wt,mtcars); b <- lm(mpg~wt+hp,mtcars); cc <- lm(mpg~wt,mtcars); aa <- coef(a)["wt"]; bb <- coef(b)["hp"]; sa <- summary(a)$coef["wt",2]; sbb <- summary(b)$coef["hp",2]; se <- sqrt(aa^2*sbb^2+bb^2*sa^2)
R$med_mt <- list(a=unname(aa), b=unname(bb), c=unname(coef(cc)["wt"]), cprime=unname(coef(b)["wt"]), ab=unname(aa*bb), sobel_se=unname(se), sobel_z=unname(aa*bb/se), sobel_p=unname(2*pnorm(-abs(aa*bb/se))), a_se=sa, b_se=sbb)
set.seed(1); Bt <- replicate(10000,{i<-sample(nrow(mtcars),replace=TRUE); x<-mtcars[i,]; coef(lm(hp~wt,x))["wt"]*coef(lm(mpg~wt+hp,x))["hp"]}); R$med_mt$boot_lo <- unname(quantile(Bt,.025)); R$med_mt$boot_hi <- unname(quantile(Bt,.975))
# --- item analysis bfi N1-N5
d <- na.omit(bf[,paste0("N",1:5)]); al <- alpha(d,check.keys=FALSE); f1 <- fa(d,1,fm="minres"); l <- as.numeric(f1$loadings)
od <- rowSums(d[,c(1,3,5)]); ev <- rowSums(d[,c(2,4)]); rr <- cor(od,ev)
R$alpha_bfiN <- list(n=nrow(d), raw=al$total$raw_alpha, std=al$total$std.alpha, rdrop=as.list(al$item.stats$r.drop), adrop=as.list(al$alpha.drop$raw_alpha), omega=sum(l)^2/(sum(l)^2+sum(1-l^2)), feldt_lo=al$feldt$lower.ci, feldt_hi=al$feldt$upper.ci)
# --- Bayes factors
slw <- reshape(sleep,idvar="ID",timevar="group",direction="wide"); R$bf_sleep_paired <- extractBF(ttestBF(slw$extra.1,slw$extra.2,paired=TRUE,rscale=0.707))$bf
R$bf_tooth_ind <- extractBF(ttestBF(formula=len~supp,data=ToothGrowth,rscale=0.707))$bf
R$bf_cor_mtcars_k1 <- extractBF(correlationBF(mtcars$wt,mtcars$mpg,rscale=1))$bf
pg <- PlantGrowth; R$bf_anova_pg <- extractBF(anovaBF(weight~group,pg))$bf
R$bf_reg_mt <- extractBF(lmBF(mpg~wt+hp,mtcars))$bf; R$bf_reg_wt_given_hp <- extractBF(lmBF(mpg~wt+hp,mtcars)/lmBF(mpg~hp,mtcars))$bf; R$bf_reg_hp_given_wt <- extractBF(lmBF(mpg~wt+hp,mtcars)/lmBF(mpg~wt,mtcars))$bf
# --- ridge/lasso mtcars
write.csv(mtcars,"mtcars.csv",row.names=FALSE)
write_json(R,"ref_b2.json",digits=NA,auto_unbox=TRUE); cat("ok\n")
