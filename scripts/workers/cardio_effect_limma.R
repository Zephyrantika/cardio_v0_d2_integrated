args <- commandArgs(trailingOnly=TRUE)
if (length(args) < 5L) stop("expression, samples, library, output and package zip paths required")
expr_path <- args[[1L]]; sample_path <- args[[2L]]; lib <- args[[3L]]; out <- args[[4L]]
dir.create(lib, recursive=TRUE, showWarnings=FALSE)
.libPaths(c(lib, .libPaths()))
for (zip_path in args[5L:length(args)]) {
  install.packages(zip_path, repos=NULL, type="win.binary", lib=lib, quiet=TRUE)
}
suppressPackageStartupMessages(library(limma, lib.loc=lib))
expr <- read.csv(expr_path, check.names=FALSE, colClasses=c(gene_id="character"))
meta <- read.csv(sample_path, stringsAsFactors=FALSE)
if (anyDuplicated(expr$gene_id) || anyDuplicated(meta$sample_id)) stop("Duplicate axis")
mat <- as.matrix(expr[,meta$sample_id,drop=FALSE]); storage.mode(mat) <- "double"
rownames(mat) <- expr$gene_id
if (any(!is.finite(mat))) stop("Nonfinite RMA input")
meta$target <- factor(meta$target, levels=c("Native","CYP51A1","DHCR24","SC5D"))
design <- model.matrix(~0+target, meta); colnames(design) <- levels(meta$target)
contrast <- makeContrasts(CYP51A1=CYP51A1-Native,DHCR24=DHCR24-Native,SC5D=SC5D-Native, levels=design)
base <- lmFit(mat,design)
fit <- contrasts.fit(base,contrast)
moderated <- eBayes(fit, trend=TRUE, robust=FALSE)
all_p <- as.vector(moderated$p.value)
global_q <- matrix(p.adjust(all_p,method="BH"), nrow=nrow(mat))
result <- do.call(rbind,lapply(seq_len(ncol(contrast)),function(j) {
 data.frame(gene_id=rownames(mat), target=colnames(contrast)[j],
 logFC=fit$coefficients[,j], average_expression=fit$Amean,
 residual_variance_unmoderated=fit$sigma^2,
 residual_variance_moderated=moderated$s2.post,
 unmoderated_t=fit$coefficients[,j]/(fit$stdev.unscaled[,j]*fit$sigma),
 moderated_t=moderated$t[,j], p_value=moderated$p.value[,j],
 q_value_within_target=p.adjust(moderated$p.value[,j],method="BH"),
 q_value_all_three_targets=global_q[,j], residual_df=fit$df.residual,
 stringsAsFactors=FALSE)
}))
write.csv(result,file.path(out,"limma_results.csv"),row.names=FALSE)
capture.output(sessionInfo(),file=file.path(out,"limma_session_info.txt"))
writeLines(c(paste("limma_version",as.character(packageVersion("limma"))),
 "variance_shrinkage_not_logFC_shrinkage", "trend_TRUE_robust_FALSE", "culture_wells_not_independent_donors"),
 file.path(out,"limma_method.txt"))
