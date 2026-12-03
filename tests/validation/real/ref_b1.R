suppressMessages({library(jsonlite);library(e1071);library(nortest);library(car);library(emmeans);library(lme4);library(afex)})
options(contrasts=c("contr.sum","contr.poly"))
R <- list()
# ---- datasets
aq <- airquality[,c("Ozone","Solar.R","Wind","Temp")]; write.csv(aq,"airquality.csv",row.names=FALSE,na="")
mt <- mtcars; mt$am_f <- mt$am; write.csv(mt,"mtcars.csv",row.names=FALSE)
tg <- ToothGrowth; tg$suppn <- as.integer(tg$supp=="VC"); tg$dosef <- tg$dose; write.csv(tg,"toothgrowth.csv",row.names=FALSE)
pg <- PlantGrowth; pg$grp <- as.character(pg$group); write.csv(pg[,c("weight","grp")],"plantgrowth.csv",row.names=FALSE)
sl <- sleep; write.csv(sl,"sleep_long.csv",row.names=FALSE)
slw <- reshape(sleep, idvar="ID", timevar="group", direction="wide"); names(slw) <- c("ID","g1","g2"); write.csv(slw,"sleep_wide.csv",row.names=FALSE)
slst <- sleepstudy; ssw <- reshape(slst[slst$Days<=3,], idvar="Subject", timevar="Days", direction="wide"); names(ssw) <- c("Subject","d0","d1","d2","d3"); write.csv(ssw,"sleepstudy_wide.csv",row.names=FALSE)
# ---- descriptives
for (v in names(aq)) { z <- na.omit(aq[[v]]); n <- length(z)
 R[[paste0("desc_",v)]] <- list(n=n, mean=mean(z), sd=sd(z), skew=skewness(z,type=2), kurt=kurtosis(z,type=2), sw_W=unname(shapiro.test(z)$statistic), sw_p=shapiro.test(z)$p.value, lil_D=unname(lillie.test(z)$statistic), lil_p=lillie.test(z)$p.value) }
# ---- correlations
vs <- c("mpg","wt","hp","disp"); cr <- list()
for (i in 1:3) for (j in (i+1):4) for (m in c("pearson","spearman")) { ct <- suppressWarnings(cor.test(mt[[vs[i]]], mt[[vs[j]]], method=m, exact=FALSE)); cr[[paste(m,vs[i],vs[j],sep="_")]] <- list(r=unname(ct$estimate), p=ct$p.value) }
R$corr <- cr
# ---- t tests
t1 <- t.test(len~supp, tg); t1e <- t.test(len~supp, tg, var.equal=TRUE); lv <- leveneTest(len~supp, tg, center=median)
R$t_tooth <- list(welch_t=unname(t1$statistic), welch_df=unname(t1$parameter), welch_p=t1$p.value, stud_t=unname(t1e$statistic), stud_p=t1e$p.value, lev_F=lv$`F value`[1], lev_p=lv$`Pr(>F)`[1])
w1 <- wilcox.test(mpg~am, mt, exact=FALSE); R$mw_mtcars <- list(W=unname(w1$statistic), p=w1$p.value)
tp <- t.test(slw$g1, slw$g2, paired=TRUE); wp <- suppressWarnings(wilcox.test(slw$g1, slw$g2, paired=TRUE))
R$paired_sleep <- list(t=unname(tp$statistic), df=unname(tp$parameter), p=tp$p.value, dz=mean(slw$g1-slw$g2)/sd(slw$g1-slw$g2), V=unname(wp$statistic), wp=wp$p.value)
# ---- ANOVA
m <- lm(weight~group, PlantGrowth); a <- Anova(m,type=3); ss <- a$`Sum Sq`; tk <- TukeyHSD(aov(weight~group,PlantGrowth))$group
R$aov_pg <- list(F=a$`F value`[2], p=a$`Pr(>F)`[2], pes=ss[2]/(ss[2]+ss[3]), lev_F=leveneTest(weight~group,PlantGrowth)$`F value`[1], kw=unname(kruskal.test(weight~group,PlantGrowth)$statistic), welch_F=unname(oneway.test(weight~group,PlantGrowth)$statistic), welch_df2=unname(oneway.test(weight~group,PlantGrowth)$parameter[2]), tukey_trt1_ctrl=tk[1,4], tukey_trt2_ctrl=tk[2,4], tukey_trt2_trt1=tk[3,4])
tg2 <- ToothGrowth; tg2$dose <- factor(tg2$dose); m2 <- lm(len~supp*dose, tg2); a2 <- Anova(m2,type=3); s2 <- a2$`Sum Sq`
R$aov_tg2 <- list(F_supp=a2$`F value`[2], F_dose=a2$`F value`[3], F_int=a2$`F value`[4], p_int=a2$`Pr(>F)`[4], pes_supp=s2[2]/(s2[2]+s2[5]), pes_dose=s2[3]/(s2[3]+s2[5]), pes_int=s2[4]/(s2[4]+s2[5]))
mt$cylf <- factor(mt$cyl); m3 <- lm(mpg~cylf+wt, mt); a3 <- Anova(m3,type=3); pr <- as.data.frame(pairs(emmeans(m3,~cylf)))
R$ancova_mt <- list(F_cyl=a3$`F value`[2], p_cyl=a3$`Pr(>F)`[2], F_wt=a3$`F value`[3], p4_6=pr$p.value[1], p4_8=pr$p.value[2], p6_8=pr$p.value[3], est4_6=pr$estimate[1])
# ---- RM-ANOVA sleepstudy days 0-3
long <- slst[slst$Days<=3,]; long$Days <- factor(long$Days); ao <- suppressMessages(aov_ez("Subject","Reaction",long,within="Days",anova_table=list(es="pes",correction="none"))); ao2 <- suppressMessages(aov_ez("Subject","Reaction",long,within="Days",anova_table=list(es="ges",correction="GG")))
Y <- as.matrix(ssw[,c("d0","d1","d2","d3")]); fr <- friedman.test(Y); mc <- suppressMessages(summary(ao)$sphericity.tests)
R$rm_ss <- list(F=ao$anova_table$F, p=ao$anova_table$`Pr(>F)`, pes=ao$anova_table$pes, ges=ao2$anova_table$ges, gg_eps=ao2$anova_table$`Pr(>F)`, mauchly_W=mc[1,1], mauchly_p=mc[1,2], fr_chi=unname(fr$statistic), fr_p=fr$p.value)
# ---- crosstab
he <- as.data.frame(margin.table(HairEyeColor,c(1,2))); hed <- he[rep(seq_len(nrow(he)),he$Freq),c("Hair","Eye")]; hed$Hair <- as.character(hed$Hair); hed$Eye <- as.character(hed$Eye)
write.csv(hed,"haireye.csv",row.names=FALSE)
tt <- table(hed$Hair,hed$Eye); ch <- suppressWarnings(chisq.test(tt)); R$xt_haireye <- list(X2=unname(ch$statistic), df=unname(ch$parameter), p=ch$p.value, V=sqrt(unname(ch$statistic)/(sum(tt)*(min(dim(tt))-1))))
t2 <- table(mtcars$am, mtcars$vs); ch2 <- suppressWarnings(chisq.test(t2,correct=FALSE)); ch2y <- suppressWarnings(chisq.test(t2)); fi <- fisher.test(t2)
R$xt_amvs <- list(X2=unname(ch2$statistic), p=ch2$p.value, yates=unname(ch2y$statistic), yates_p=ch2y$p.value, fisher_p=fi$p.value, phi=sqrt(unname(ch2$statistic)/sum(t2)))
write_json(R, "ref_b1.json", digits=NA, auto_unbox=TRUE)
cat("ok\n")
