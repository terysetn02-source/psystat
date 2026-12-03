suppressMessages(library(lavaan))
m <- '
ind60 =~ x1 + x2 + x3
dem60 =~ y1 + y2 + y3 + y4
dem65 =~ y5 + y6 + y7 + y8
dem60 ~ ind60
dem65 ~ ind60 + dem60
y1 ~~ y5
y2 ~~ y4 + y6
y3 ~~ y7
y4 ~~ y8
y6 ~~ y8'
for (est in c("ML","MLR")) { f <- sem(m, PoliticalDemocracy, estimator=est); fm <- fitMeasures(f,"all"); write.csv(data.frame(name=names(fm),value=as.numeric(fm)),sprintf("ref_sem_%s_fit.csv",est),row.names=FALSE); write.csv(parameterEstimates(f,standardized=TRUE),sprintf("ref_sem_%s_pe.csv",est),row.names=FALSE) }
cat("ok\n")
