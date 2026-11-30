extract_mast_target <- function(dt,target_contrast,programs) {
  # Convert to base data.frame before subsetting: data.table resolves bare names in columns.
  frame<-as.data.frame(dt)
  selected<-frame$contrast==target_contrast
  p<-frame[selected & frame$component=='H',c('primerid','Pr(>Chisq)'),drop=FALSE]
  f<-frame[selected & frame$component=='logFC',c('primerid','coef','ci.lo','ci.hi'),drop=FALSE]
  names(p)<-c('program_id','p_value');names(f)<-c('program_id','log2FC','ci_lo','ci_hi')
  if (anyDuplicated(p$program_id) || anyDuplicated(f$program_id)) stop('Duplicate target contrast/program')
  result<-merge(data.frame(program_id=programs),merge(f,p,by='program_id',all=TRUE),by='program_id',all.x=TRUE)
  if (nrow(result)!=length(programs) || anyDuplicated(result$program_id)) stop('Target/program cardinality failed')
  result
}
